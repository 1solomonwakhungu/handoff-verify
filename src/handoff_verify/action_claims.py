"""Deterministic extraction of concrete tool-backed action-completion claims.

Detects when an assistant's final handoff asserts that it executed a concrete
tool-backed action (running tests/build/lint, sending a message/email/webhook,
committing/pushing/opening/merging a PR, deploying/publishing, running database
migrations, creating/editing/deleting files, executing a shell command, or
performing an external resource mutation).

False-positive discipline:
- Skips fenced code blocks, Markdown blockquotes, prospective sections
  ("Next steps", "Follow-ups", "TODO", etc.), double-quoted text, and inline
  code spans (for prose action patterns).
- Suppresses negations, conditionals, hypotheticals, modals, future tense,
  recommendations, questions, user/system-as-actor statements, historical
  passive reports ("was merged yesterday by Bob", "root cause: ..."), and
  third-person descriptive prose about what code/CI/services do.
- Every regex and clause scan is bounded/linear (ReDoS-free, O(N)).
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Sequence
from dataclasses import dataclass

from handoff_verify.models import Claim
from handoff_verify.parsers._common import _safe_shlex_split, _split_shell_segments, _strip_heredocs

# Action categories supported by both extractor and verifier.
ACTION_TYPES: frozenset[str] = frozenset(
    {
        "test_run",
        "build",
        "lint",
        "git_commit",
        "git_push",
        "pr_create",
        "pr_merge",
        "message_send",
        "deploy",
        "migration",
        "file_write",
        "file_delete",
        "command_run",
        "external_tool",
    }
)

# --- Structural / Markdown Suppression ---

_BLOCKQUOTE_LINE_RE = re.compile(r"^\s*>")
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")
_PROSPECTIVE_SECTION_RE = re.compile(
    r"^(?:#{1,6}\s+)?(?:\*\*)?(?:"
    r"follow[- ]?ups?|next\s+steps?|todos?|future\s+work|remaining\s+work|"
    r"suggested\s+(?:changes?|follow[- ]?ups?|next\s+steps?)|"
    r"recommended\s+(?:next\s+steps?|actions?)|recommendations?|"
    r"how\s+to\s+(?:run|test|verify|deploy|use)|"
    r"proposed\s+(?:plan|changes?)|release\s+plan|verification\s+plan"
    r")(?:\*\*)?\s*:?\s*$",
    re.IGNORECASE,
)

# Mask double-quoted / curly-quoted spans and inline code spans (both double and single backticks).
_QUOTED_TEXT_RE = re.compile(r'"[^"\n]{1,500}"|\u201c[^\u201d\n]{1,500}\u201d')
_DOUBLE_BACKTICK_RE = re.compile(r"``(?:[^`\n]|`(?!`)){1,300}``")
_INLINE_CODE_RE = re.compile(r"`[^`\n]{1,300}`")

# --- Guard Patterns (Negation, Conditional, Modal, Question, Descriptive, History) ---

_QUESTION_START_RE = re.compile(
    r"^\s*(?:did\s+you|do\s+you|would\s+you|should\s+i|shall\s+i|can\s+i|could\s+i|"
    r"want\s+me\s+to|would\s+you\s+like(?:\s+me)?\s+to|has\s+anyone|have\s+you)\b",
    re.IGNORECASE,
)

_NEGATION_PREFIX_RE = re.compile(
    r"(?:\b(?:"
    r"did\s+not|didn't|do\s+not|don't|does\s+not|doesn't|"
    r"have\s+not|haven't|has\s+not|hasn't|had\s+not|hadn't|"
    r"was\s+not|wasn't|were\s+not|weren't|is\s+not|isn't|are\s+not|aren't|"
    r"never|not\s+yet|not|without|unable\s+to|cannot|can't|couldn't|could\s+not|"
    r"failed\s+to|skip(?:ped|ping)?|omitted|declined\s+to|refused\s+to|"
    r"opted\s+not\s+to|chose\s+not\s+to|left\s+un(?:pushed|committed|tested|merged|deployed|sent)|"
    r"none\s+of(?:\s+the)?|neither|no\s+(?:indication|evidence|proof|sign|guarantee)(?:\s+that)?"
    r")\b|"
    r"\b(?:no|zero|0)\s+$)",
    re.IGNORECASE,
)

_NEGATION_SUFFIX_RE = re.compile(
    r"^\s*(?:\([^)\n]{0,40}\b(?:not\s+(?:yet\s+)?"
    r"(?:run|executed|pushed|committed|sent|deployed|merged|applied|tested)|"
    r"skipped|untested|pending|dry[- ]?run)\b[^)\n]{0,40}\)|"
    r"(?:—|–|-|:)\s*(?:not\s+(?:yet\s+)?"
    r"(?:run|executed|pushed|committed|sent|deployed|merged|applied|tested)|"
    r"skipped|pending))",
    re.IGNORECASE,
)

# Post-verb object negation ("I sent no personal data", "I made no edits", "ran no tests")
_POST_VERB_NEGATION_RE = re.compile(
    r"\b(?:sent|pushed|committed|opened|created|merged|deployed|ran|run|executed|applied|"
    r"deleted|removed|edited|updated|wrote|posted|notified|emailed|messaged|triggered)\s+"
    r"(?:no|nothing|none|zero|0)\b",
    re.IGNORECASE,
)

_MODAL_OR_HYPOTHETICAL_PREFIX_RE = re.compile(
    r"\b(?:"
    r"will|won't|would|wouldn't|could|should|can|may|might|must|"
    r"need\s+to|needs\s+to|needed\s+to|going\s+to|gonna|"
    r"plan\s+to|planning\s+to|planned\s+to|intend\s+to|about\s+to|ready\s+to|"
    r"want\s+me\s+to|like\s+me\s+to|happy\s+to|feel\s+free\s+to|"
    r"you\s+(?:can|could|should|may|might|will|need\s+to|must)|"
    r"we\s+(?:can|could|should|may|might|will|need\s+to|must)|"
    r"please|consider|recommend(?:ed|ing)?|suggest(?:ed|ing)?|"
    r"try\s+(?:running|pushing|deploying|sending)|"
    r"next\s+step|todo|to\s+verify|in\s+order\s+to|so\s+that|"
    r"make\s+(?:the\s+|this\s+)?change\s+so|"
    r"ensure(?:\s+that)?|make\s+sure(?:\s+that)?|verify\s+that|confirm\s+that|check\s+that|"
    r"hypothetically|for\s+example|e\.g\.|for\s+instance|such\s+as|example\s*:|"
    r"whether|expect(?:ed|ing)?\s+to|supposed\s+to|waiting\s+(?:for|to)|"
    r"before\s+(?:merging|pushing|deploying|releasing|committing|sending)"
    r")\b",
    re.IGNORECASE,
)

_CONDITIONAL_PREFIX_RE = re.compile(
    r"\b(?:if|when|whenever|once|until|unless|assuming|suppose|provided\s+that|"
    r"in\s+case|after\s+(?:you|we|it|they|ci|github|vercel|merge|merging))\b",
    re.IGNORECASE,
)

# Reporting, diagnostic, or purpose prefixes ("The log shows...", "Root cause:...", "so all tests")
_REPORTING_OR_DIAGNOSTIC_PREFIX_RE = re.compile(
    r"(?:\b(?:"
    r"shows?|showed|says?|said|asserts?|asserted|checks?|verifies|"
    r"indicates?|indicated|logs?|logged|reports?|reported|prints?|printed|"
    r"claims?|claimed|states?|stated|mentions?|mentioned|proves?|proved|"
    r"flags?\s+(?:phrases?|claims?|text)"
    r")\s+(?:that\s+)?$|"
    r"\b(?:root\s+cause|bug|cause|symptom|finding|regression)\s*:\s*|"
    r"\bso\s+$)",
    re.IGNORECASE,
)

# Passive history / third-party attribution ("was merged yesterday by Bob", "was pushed by Alice")
_PASSIVE_HISTORY_OR_AGENT_RE = re.compile(
    r"\b(?:"
    r"by\s+(?:[A-Z][a-z]+|someone|another|a\s+user|the\s+(?:user|team|author|bot|ci|workflow|"
    r"pipeline|system|cron|caller|client|service))|"
    r"yesterday|last\s+(?:week|month|year|night)|"
    r"(?:\d+|two|three|several|a\s+few)\s+(?:days?|weeks?|months?|hours?)\s+ago|"
    r"earlier\s+this\s+(?:week|month)|previously|historically|originally|"
    r"before\s+the\s+(?:commit|change|fix|release|deploy|migration)|"
    r"in\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)"
    r")\b",
    re.IGNORECASE,
)

_USER_OR_SYSTEM_SUBJECT_RE = re.compile(
    r"\b(?:"
    r"you|the\s+user|a\s+user|users|someone|they|the\s+caller|the\s+client|"
    r"the\s+(?:function|method|handler|endpoint|service|worker|script|hook|workflow|"
    r"pipeline|job|test|cli|tool|app|server|agent|assistant|bot|voice\s+assistant|"
    r"webhook|cron|trigger|action|command|module|class|component|library|package|pr|commit|log)|"
    r"this\s+(?:function|method|handler|endpoint|service|worker|script|hook|workflow|"
    r"pipeline|job|test|cli|tool|app|server|agent|assistant|bot|webhook|pr|commit|change|fix)|"
    r"ci|github\s+actions|vercel|netlify|circleci|jenkins|gitlab\s+ci|dependabot"
    r")\s+(?:has\s+|have\s+|had\s+|just\s+|already\s+|automatically\s+|also\s+)?$",
    re.IGNORECASE,
)

# Non-predicate failure/error modifiers that should NOT cancel a success claim:
# e.g. "All tests passed after I fixed the failing import." or "including the timeout test".
_BENIGN_FAILURE_MODIFIER_RE = re.compile(
    r"(?:\bafter\s+(?:(?:I|we)\s+)?(?:fix(?:ed|ing)|resolv(?:ed|ing)|patch(?:ed|ing)|"
    r"correct(?:ed|ing)|updat(?:ed|ing))\b[^.;,]{0,60}|"
    r"\b(?:0|zero|no|without(?:\s+any)?)\s+(?:errors?|failures?|failing\s+tests?|issues?)\b|"
    r"\b(?:failing|failed|error|timeout)\s+"
    r"(?:import|test|tests|check|case|cases|spec|handler|handling|message|path|code|branch|guard|config|value)\b|"
    r"\b(?:the|a|an)\s+(?:timeout|error|failure)\b)",
    re.IGNORECASE,
)

_FAILURE_ACK_RE = re.compile(
    r"\b(?:"
    r"fail(?:ed|s|ing|ure|ures)?|error(?:ed|s)?|broken|crash(?:ed|ing)?|"
    r"did\s+not\s+pass|didn't\s+pass|not\s+pass(?:ing)?|"
    r"timed?\s+out|timeout|rejected|denied|refused|aborted|"
    r"non-?zero|exit\s+code\s+[1-9]\d*|exited\s+(?:with\s+)?(?:code\s+)?[1-9]\d*|"
    r"tried\s+to|attempted\s+to|attempting\s+to"
    r")\b",
    re.IGNORECASE,
)

_SUCCESS_CUE_RE = re.compile(
    r"\b(?:"
    r"pass(?:ed|es|ing)?|succeed(?:ed|s)?|success(?:ful|fully)?|"
    r"clean(?:ly)?|green|ok|zero\s+(?:errors?|failures?|warnings?|issues?)|"
    r"0\s+(?:errors?|failures?|warnings?|issues?)|no\s+(?:errors?|failures?|issues?|lint\s+errors?)|"
    r"without\s+(?:any\s+)?(?:errors?|failures?|issues?)|"
    r"exited\s+(?:with\s+)?(?:code\s+)?0|exit\s+code\s+0|all\s+clear"
    r")\b",
    re.IGNORECASE,
)

_ATTEMPT_PREFIX_RE = re.compile(r"\b(?:tried|attempted)\s+to\s+$", re.IGNORECASE)

# Clause boundary used when slicing local prefix/suffix around a match.
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:;|\s+—\s+|\s+–\s+|,\s+(?:but|however|though|although|while|and\s+(?:the\s+)?(?:deploy|build|lint|push|pr|migration|test))|"
    r"\b(?:but|however|though|although)\b)"
)

# --- Shell Command Parsing & Classification (shared with verifier) ---

_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_LINE_CONT_RE = re.compile(r"\\\r?\n")
_SHELL_CONTROL_KEYWORDS: frozenset[str] = frozenset(
    {"if", "then", "elif", "else", "fi", "do", "done", "while", "until", "in", "{", "}", "!"}
)
_NOOP_INFO_FLAGS: frozenset[str] = frozenset(
    {"--help", "-h", "--version", "-V", "--collect-only", "--co"}
)
_DRY_RUN_FLAGS: frozenset[str] = frozenset({"--dry-run"})

# Value-taking option tables per wrapper executable.
_UV_GLOBAL_VALUE_FLAGS: frozenset[str] = frozenset(
    {"-C", "--directory", "--project", "-p", "--python", "--cache-dir", "--config-file"}
)
_UV_RUN_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--extra",
        "--group",
        "--only-group",
        "--no-group",
        "--with",
        "--with-editable",
        "--with-requirements",
        "--python",
        "-p",
        "--directory",
        "-C",
        "--project",
        "--package",
        "--env-file",
        "--index",
        "--index-url",
        "--extra-index-url",
    }
)
_UVX_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--from",
        "--with",
        "--with-editable",
        "--python",
        "-p",
        "--index",
        "--index-url",
        "--extra-index-url",
        "--spec",
    }
)
_PKG_MGR_VALUE_FLAGS: frozenset[str] = frozenset(
    {"--filter", "-F", "--prefix", "-C", "--dir", "--cwd", "--workspace", "-w"}
)
_GH_VALUE_FLAGS: frozenset[str] = frozenset({"-R", "--repo", "--hostname"})
_DOCKER_EXEC_VALUE_FLAGS: frozenset[str] = frozenset(
    {"-e", "--env", "--env-file", "-u", "--user", "-w", "--workdir", "--index"}
)

_TEST_EXECUTABLES: frozenset[str] = frozenset(
    {
        "pytest",
        "py.test",
        "jest",
        "vitest",
        "mocha",
        "ava",
        "tap",
        "playwright",
        "cypress",
        "rspec",
        "phpunit",
        "ctest",
        "tox",
        "nox",
        "bats",
        "unittest",
    }
)

_LINT_EXECUTABLES: frozenset[str] = frozenset(
    {
        "ruff",
        "eslint",
        "prettier",
        "flake8",
        "pylint",
        "black",
        "isort",
        "biome",
        "stylelint",
        "oxlint",
        "gofmt",
        "golangci-lint",
        "rubocop",
        "shellcheck",
        "hadolint",
        "markdownlint",
        "yamllint",
        "pre-commit",
        "rustfmt",
    }
)

_BUILD_EXECUTABLES: frozenset[str] = frozenset(
    {
        "tsc",
        "mypy",
        "pyright",
        "basedpyright",
        "ty",
        "webpack",
        "esbuild",
        "rollup",
        "tsup",
        "vite",
        "cmake",
        "gcc",
        "g++",
        "clang",
        "rustc",
        "javac",
        "xcodebuild",
    }
)

_DEPLOY_EXECUTABLES: frozenset[str] = frozenset(
    {
        "vercel",
        "netlify",
        "wrangler",
        "terraform",
        "pulumi",
        "helm",
        "heroku",
        "railway",
        "kamal",
        "ansible-playbook",
        "twine",
    }
)

_MAIL_EXECUTABLES: frozenset[str] = frozenset({"sendmail", "mail", "mailx", "mutt"})

_READ_ONLY_CLI_EQUIVALENTS: frozenset[str] = frozenset(
    {"rg", "grep", "egrep", "fgrep", "ag", "ack", "find", "fd", "ls", "cat", "head", "tail"}
)

_INTERPRETER_PROGS: frozenset[str] = frozenset(
    {"python", "python3", "py", "node", "nodejs", "ruby", "perl", "bash", "sh", "zsh"}
)


@dataclass(frozen=True)
class ParsedShellSegment:
    """Normalized, unwrapped single command segment parsed from a shell command."""

    raw_segment: str
    tokens: tuple[str, ...]  # original-case unwrapped tokens
    prog: str  # lowercase basename of executable (without @version)
    args: tuple[str, ...]  # original-case arguments after prog
    categories: frozenset[str]
    core_sig: tuple[str, str | None] | None
    is_dry_run: bool = False
    is_noop: bool = False


@dataclass(frozen=True)
class ParsedShellClause:
    """Single top-level `;`-delimited shell clause containing one or more chained segments."""

    segments: tuple[ParsedShellSegment, ...]
    has_and_chain: bool
    has_or_chain: bool
    has_pipe: bool
    is_last_clause: bool


def _skip_wrapper_flags(
    toks: list[str], start: int, value_flags: frozenset[str], *, stop_at_double_dash: bool = True
) -> int:
    idx = start
    while idx < len(toks):
        t = toks[idx]
        if stop_at_double_dash and t == "--":
            return idx + 1
        if not t.startswith("-"):
            break
        if t in value_flags and idx + 1 < len(toks):
            idx += 2
        else:
            idx += 1
    return idx


def _strip_shell_wrappers(tokens: list[str]) -> list[str]:
    """Strip leading env vars, shell keywords, and transparent wrappers (uv run, npx, sidefx...)."""
    toks = list(tokens)
    for _ in range(12):
        # Strip leading shell control keywords (`if`, `then`, `do`, `{`, `!`) and env assignments
        while toks and (
            toks[0] in _SHELL_CONTROL_KEYWORDS
            or _ENV_ASSIGN_RE.match(toks[0])
            or toks[0] in ("(", ")")
        ):
            toks.pop(0)
        # Peel glued opening `(` / `{` from first token (e.g. `(npx` -> `npx`)
        if toks and toks[0].startswith(("(", "{")) and len(toks[0]) > 1:
            toks[0] = toks[0].lstrip("({")
            continue
        # Handle `for VAR in ...` prefix by dropping until after `do` if present
        if toks and toks[0] == "for" and "do" in toks:
            toks = toks[toks.index("do") + 1 :]
            continue
        if not toks:
            break

        raw_base = posixpath.basename(toks[0])
        # Strip `@version` / `@latest` from launcher package names (`sidefx@latest`)
        base = (
            raw_base.split("@", 1)[0]
            if "@" in raw_base and not raw_base.startswith("@")
            else raw_base
        )

        # `uvx [--from pkg] <cmd...>` / `pipx run [--spec pkg] <cmd...>`
        if base in ("uvx", "pipx") and len(toks) >= 2:
            start = 2 if (base == "pipx" and toks[1] == "run") else 1
            idx = _skip_wrapper_flags(toks, start, _UVX_VALUE_FLAGS)
            if idx < len(toks):
                toks = toks[idx:]
                continue
            break

        # `sidefx[@ver] wrap [flags...] -- <cmd...>`
        if base == "sidefx" and len(toks) >= 2 and toks[1] == "wrap":
            if "--" in toks:
                toks = toks[toks.index("--") + 1 :]
                continue
            break

        # `uv [--directory dir] run [--extra dev ...] <cmd...>`
        if base == "uv":
            sub_idx = _skip_wrapper_flags(
                toks, 1, _UV_GLOBAL_VALUE_FLAGS, stop_at_double_dash=False
            )
            if sub_idx < len(toks) and toks[sub_idx] == "run":
                cmd_idx = _skip_wrapper_flags(toks, sub_idx + 1, _UV_RUN_VALUE_FLAGS)
                if cmd_idx < len(toks):
                    toks = toks[cmd_idx:]
                    continue
            elif sub_idx > 1 and sub_idx < len(toks):
                # `uv --directory x build` -> `uv build`
                toks = [toks[0]] + toks[sub_idx:]
                break

        # `npx`, `bunx`, `pnpx`
        if base in ("npx", "bunx", "pnpx"):
            idx = _skip_wrapper_flags(toks, 1, frozenset({"-p", "--package", "--prefix"}))
            if idx < len(toks):
                toks = toks[idx:]
                continue
            break

        # `poetry run`, `pipenv run`, `pdm run`, `hatch run`, `rye run`, `coverage run`
        if (
            base in ("poetry", "pipenv", "pdm", "hatch", "rye", "coverage")
            and len(toks) >= 2
            and toks[1] == "run"
        ):
            idx = _skip_wrapper_flags(
                toks, 2, frozenset({"--source", "--rcfile", "--data-file", "-C", "--directory"})
            )
            if idx < len(toks):
                if base == "coverage" and toks[idx] == "-m":
                    toks = ["python3"] + toks[idx:]
                else:
                    toks = toks[idx:]
                continue
            break

        if base == "bundle" and len(toks) >= 2 and toks[1] == "exec":
            toks = toks[2:]
            continue

        # `npm exec -- vitest`, `pnpm exec vitest`, `yarn exec vitest`
        if base in ("pnpm", "yarn", "npm", "bun"):
            sub_idx = _skip_wrapper_flags(toks, 1, _PKG_MGR_VALUE_FLAGS, stop_at_double_dash=False)
            if sub_idx < len(toks) and toks[sub_idx] == "exec":
                cmd_idx = _skip_wrapper_flags(toks, sub_idx + 1, _PKG_MGR_VALUE_FLAGS)
                if cmd_idx < len(toks):
                    toks = toks[cmd_idx:]
                    continue

        if base in ("sudo", "env", "nohup", "time", "command"):
            idx = 1
            while idx < len(toks) and (
                toks[idx].startswith("-") or _ENV_ASSIGN_RE.match(toks[idx])
            ):
                if base == "sudo" and toks[idx] in ("-u", "-g", "-p", "-C"):
                    idx += 2
                else:
                    idx += 1
            if idx < len(toks):
                toks = toks[idx:]
                continue
            break

        if base == "nice" and len(toks) >= 2:
            idx = _skip_wrapper_flags(toks, 1, frozenset({"-n", "--adjustment"}))
            if idx < len(toks):
                toks = toks[idx:]
                continue
            break

        if base == "timeout" and len(toks) >= 2:
            idx = _skip_wrapper_flags(toks, 1, frozenset({"-k", "-s", "--kill-after", "--signal"}))
            if idx < len(toks):
                idx += 1  # skip duration argument
            if idx < len(toks):
                toks = toks[idx:]
                continue
            break

        # `docker exec [flags] <container> <cmd...>` or `docker compose exec [flags] <svc> <cmd...>`
        if base == "docker" and len(toks) >= 3:
            if toks[1] == "exec":
                idx = _skip_wrapper_flags(toks, 2, _DOCKER_EXEC_VALUE_FLAGS)
                if idx + 1 < len(toks):
                    toks = toks[idx + 1 :]  # skip container name
                    continue
            elif toks[1] == "compose" and len(toks) >= 5 and toks[2] == "exec":
                idx = _skip_wrapper_flags(toks, 3, _DOCKER_EXEC_VALUE_FLAGS)
                if idx + 1 < len(toks):
                    toks = toks[idx + 1 :]  # skip service name
                    continue

        break

    # Strip trailing closing parens/braces left by subshells `(pytest)` or `(cd web && npm test)`
    while toks and toks[-1] in (")", "}", ";"):
        toks.pop()
    if toks and toks[-1].endswith((")", "}")) and len(toks[-1]) > 1:
        toks[-1] = toks[-1].rstrip(")}")
    return toks


def _extract_subshell_and_substitution_bodies(text: str) -> list[str]:
    """Extract inner commands from `( ... )`, `$( ... )`, and `{ ...; }` in linear time."""
    bodies: list[str] = []
    # 1. Strip outer matching parens/braces around the whole segment
    s = text.strip()
    if (s.startswith("(") and s.endswith(")")) or (s.startswith("{") and s.endswith("}")):
        inner = s[1:-1].strip()
        if inner:
            bodies.append(inner)
            return bodies

    # 2. Extract `$(...)` command substitutions (outside single quotes)
    in_sq = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "'" and not in_sq:
            in_sq = True
        elif ch == "'" and in_sq:
            in_sq = False
        elif not in_sq and ch == "$" and i + 1 < n and s[i + 1] == "(":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if s[j] == "(":
                    depth += 1
                elif s[j] == ")":
                    depth -= 1
                j += 1
            if depth == 0:
                inner = s[i + 2 : j - 1].strip()
                if inner:
                    bodies.append(inner)
                i = j
                continue
        i += 1
    return bodies


def _git_subcommand(tokens: list[str]) -> str | None:
    """Return the git subcommand skipping global git flags like `-C dir` or `-c k=v`."""
    idx = 1
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in ("-C", "-c", "--git-dir", "--work-tree", "--namespace"):
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        return tok.lower()
    return None


def _gh_subcommand_args(tokens: list[str]) -> list[str]:
    """Return `gh` positional args skipping global flags like `-R owner/repo`."""
    idx = _skip_wrapper_flags(tokens, 1, _GH_VALUE_FLAGS, stop_at_double_dash=False)
    return [t.lower() for t in tokens[idx:]]


def _classify_unwrapped_tokens(tokens: list[str]) -> tuple[frozenset[str], bool, bool]:
    """Return `(categories, is_dry_run, is_noop)` for unwrapped original-case tokens."""
    if not tokens:
        return frozenset(), False, False

    raw_base = posixpath.basename(tokens[0])
    prog = (
        raw_base.split("@", 1)[0] if "@" in raw_base and not raw_base.startswith("@") else raw_base
    ).lower()
    args = tokens[1:]
    low_args = [t.lower() for t in args]

    # Global no-op / info flags (I2): never count as executing an action
    if any(a in _NOOP_INFO_FLAGS for a in args):
        return frozenset(), False, True

    is_dry_run = any(a in _DRY_RUN_FLAGS for a in low_args)
    if is_dry_run:
        return frozenset(), True, False

    cats: set[str] = set()

    # Python / Node / Deno / Shell scripts
    if prog in ("python", "python3", "py") or re.fullmatch(r"python3\.\d+", prog):
        if len(low_args) >= 2 and low_args[0] == "-m":
            mod = low_args[1]
            if mod in ("pytest", "unittest", "doctest"):
                cats.add("test_run")
            elif mod in ("build", "hatch", "mypy", "pyright", "compileall"):
                cats.add("build")
            elif mod in ("ruff", "flake8", "black", "isort", "pylint"):
                cats.add("lint")
            elif mod in ("alembic", "yoyo"):
                if any(a in ("upgrade", "downgrade", "stamp", "apply") for a in low_args[2:]):
                    cats.add("migration")
            elif mod == "twine" and "upload" in low_args[2:]:
                cats.add("deploy")
            elif mod == "handoff_verify" and "eval" in low_args:
                cats.add("test_run")
        else:
            script_arg = next((a for a in low_args if not a.startswith("-")), "")
            script_base = posixpath.basename(script_arg)
            if script_base == "manage.py":
                if "migrate" in low_args:
                    cats.add("migration")
                elif "test" in low_args:
                    cats.add("test_run")
            elif script_base.endswith(".py"):
                if "test" in script_base:
                    cats.add("test_run")
                if "deploy" in script_base or "release" in script_base:
                    cats.add("deploy")
                if "migrat" in script_base:
                    cats.add("migration")
                if "build" in script_base:
                    cats.add("build")

    if prog in ("bash", "sh", "zsh") and low_args and not low_args[0].startswith("-"):
        script_base = posixpath.basename(low_args[0])
        if "test" in script_base:
            cats.add("test_run")
        if "build" in script_base:
            cats.add("build")
        if "lint" in script_base:
            cats.add("lint")
        if "deploy" in script_base or "release" in script_base:
            cats.add("deploy")
        if "migrat" in script_base:
            cats.add("migration")
        if any(k in script_base for k in ("notify", "send", "mail", "slack", "webhook")):
            cats.add("message_send")

    if prog in ("node", "nodejs"):
        if "--test" in low_args or any(
            ("test" in posixpath.basename(a)) and a.endswith((".js", ".mjs", ".cjs", ".ts"))
            for a in low_args
        ):
            cats.add("test_run")
        if any(
            ("build" in posixpath.basename(a)) and a.endswith((".js", ".mjs", ".cjs", ".ts"))
            for a in low_args
        ):
            cats.add("build")
        if any(
            ("deploy" in posixpath.basename(a)) and a.endswith((".js", ".mjs", ".cjs", ".ts"))
            for a in low_args
        ):
            cats.add("deploy")

    if prog == "deno":
        sub = low_args[0] if low_args else ""
        if sub == "test":
            cats.add("test_run")
        elif sub in ("check", "compile", "bundle"):
            cats.add("build")
        elif sub in ("lint", "fmt"):
            cats.add("lint")

    if prog in _TEST_EXECUTABLES:
        cats.add("test_run")
    if prog in _LINT_EXECUTABLES:
        cats.add("lint")
    if prog in _BUILD_EXECUTABLES:
        cats.add("build")
    if prog in _MAIL_EXECUTABLES:
        cats.add("message_send")

    # Deploy CLIs with strict mutating subcommand checks (I2)
    if prog in _DEPLOY_EXECUTABLES:
        first_pos = next((a for a in low_args if not a.startswith("-")), "")
        if prog == "twine":
            if "upload" in low_args:
                cats.add("deploy")
        elif prog == "terraform":
            if first_pos in ("apply", "destroy"):
                cats.add("deploy")
        elif prog == "pulumi":
            if first_pos in ("up", "destroy"):
                cats.add("deploy")
        elif prog == "helm":
            if first_pos in ("upgrade", "install"):
                cats.add("deploy")
        elif prog == "vercel":
            # `vercel` / `vercel --prod` / `vercel deploy` deploys; `vercel ls/logs` do not
            if first_pos in ("", "deploy", "promote", "redeploy"):
                cats.add("deploy")
        elif prog == "wrangler":
            if first_pos in ("deploy", "publish") or (
                first_pos == "pages" and "deploy" in low_args
            ):
                cats.add("deploy")
        elif prog == "netlify":
            if first_pos == "deploy":
                cats.add("deploy")
        elif prog == "railway":
            if first_pos in ("up", "deploy", "redeploy"):
                cats.add("deploy")
        elif prog == "kamal":
            if first_pos in ("deploy", "redeploy", "setup"):
                cats.add("deploy")
        elif prog == "heroku":
            if first_pos in ("container:release", "releases:rollback"):
                cats.add("deploy")
        else:
            cats.add("deploy")

    if prog == "handoff-verify" and low_args and low_args[0] == "eval":
        cats.add("test_run")

    # Package managers (`npm`, `pnpm`, `yarn`, `bun`) with flag skipping (B6)
    if prog in ("npm", "pnpm", "yarn", "bun"):
        sub_idx = _skip_wrapper_flags(tokens, 1, _PKG_MGR_VALUE_FLAGS, stop_at_double_dash=False)
        rem = [t.lower() for t in tokens[sub_idx:]]
        sub = rem[0] if rem else ""
        script = rem[1] if sub == "run" and len(rem) >= 2 else sub
        if script in ("test", "t", "vitest", "jest") or (
            script.startswith("test:") or script.endswith(":test")
        ):
            cats.add("test_run")
        elif script in ("build", "typecheck", "type-check", "check-types", "tsc", "compile") or (
            script.startswith(("build:", "typecheck:"))
        ):
            cats.add("build")
        elif script in ("lint", "format", "fmt", "prettier", "check") or (
            script.startswith(("lint:", "format:", "fmt:"))
        ):
            cats.add("lint")
        elif script in ("deploy", "release", "publish") or script.startswith("deploy:"):
            cats.add("deploy")
        elif "migrate" in script:
            cats.add("migration")

    # Monorepo / polyglot task runners: turbo, nx, bazel (B6)
    if prog in ("turbo", "nx"):
        pos = [a for a in low_args if not a.startswith("-")]
        if pos and pos[0] == "run":
            pos = pos[1:]
        for p in pos[:2]:
            task = p.rsplit(":", 1)[-1]
            if task == "test" or task.startswith("test"):
                cats.add("test_run")
            elif task in ("build", "typecheck", "compile"):
                cats.add("build")
            elif task in ("lint", "format", "fmt"):
                cats.add("lint")
            elif task in ("deploy", "release"):
                cats.add("deploy")

    if prog == "bazel":
        first_pos = next((a for a in low_args if not a.startswith("-")), "")
        if first_pos == "test":
            cats.add("test_run")
        elif first_pos == "build":
            cats.add("build")

    if prog == "next" and low_args and low_args[0] == "build":
        cats.add("build")

    if prog in ("uv", "hatch", "poetry", "flit"):
        first_pos = next((a for a in low_args if not a.startswith("-")), "")
        if first_pos == "build":
            cats.add("build")
        elif first_pos == "publish":
            cats.add("deploy")

    if prog == "cargo":
        # Skip optional `+nightly` toolchain selector (B6)
        c_args = [a for a in low_args if not a.startswith("+")]
        sub = c_args[0] if c_args else ""
        if sub in ("test", "nextest"):
            cats.add("test_run")
        elif sub in ("build", "check"):
            cats.add("build")
        elif sub in ("clippy", "fmt"):
            cats.add("lint")
        elif sub == "publish":
            cats.add("deploy")

    if prog == "go":
        sub = low_args[0] if low_args else ""
        if sub == "test":
            cats.add("test_run")
        elif sub in ("build", "vet"):
            cats.add("build")
        elif sub == "fmt":
            cats.add("lint")

    if prog in ("make", "just"):
        if "-n" in args or "--just-print" in low_args:
            return frozenset(), True, False
        targets = [a for a in low_args if not a.startswith("-") and "=" not in a]
        if not targets:
            cats.add("build")
        for t in targets:
            if "test" in t or t == "check":
                cats.add("test_run")
            if "build" in t or t in ("all", "compile", "typecheck"):
                cats.add("build")
            if "lint" in t or "fmt" in t or "format" in t:
                cats.add("lint")
            if "deploy" in t or "release" in t or "publish" in t:
                cats.add("deploy")
            if "migrat" in t:
                cats.add("migration")

    if prog in ("mvn", "mvnw", "gradle", "gradlew", "dotnet", "swift", "mix", "zig"):
        if any(a == "test" or ":test" in a or a.startswith("test") for a in low_args):
            cats.add("test_run")
        if any(
            a in ("build", "compile", "package", "assemble") or ":build" in a or ":assemble" in a
            for a in low_args
        ):
            cats.add("build")
        if "ecto.migrate" in low_args:
            cats.add("migration")

    # Git operations (I2: check `-n` on push; do NOT treat local `git merge` as `pr_merge`)
    if prog == "git":
        sub = _git_subcommand(tokens)
        if sub == "commit":
            cats.add("git_commit")
        elif sub == "push":
            if "-n" in args:
                return frozenset(), True, False
            cats.add("git_push")
        elif sub == "rm":
            cats.add("file_delete")
            cats.add("file_write")
        elif sub in ("mv", "apply"):
            cats.add("file_write")

    # GitHub / GitLab CLIs (B6: support `gh -R owner/repo pr create`, `gh api .../merge`,
    # `gh workflow run`)
    if prog == "gh":
        gh_args = _gh_subcommand_args(tokens)
        if len(gh_args) >= 2:
            pair = (gh_args[0], gh_args[1])
            if pair == ("pr", "create"):
                cats.add("pr_create")
            elif pair == ("pr", "merge"):
                cats.add("pr_merge")
            elif pair in (("pr", "comment"), ("issue", "comment"), ("pr", "review")):
                cats.add("message_send")
                cats.add("external_tool")
            elif pair == ("release", "create"):
                cats.add("deploy")
            elif pair == ("workflow", "run") or pair in (
                ("issue", "create"),
                ("issue", "close"),
                ("issue", "edit"),
                ("pr", "close"),
                ("pr", "edit"),
            ):
                cats.add("external_tool")
            elif gh_args[0] == "api":
                api_joined = " ".join(gh_args[1:])
                if "/merge" in api_joined:
                    cats.add("pr_merge")
                elif "/pulls" in api_joined and any(
                    f in gh_args for f in ("-f", "-F", "--raw-field", "--field", "post")
                ):
                    cats.add("pr_create")
                elif "/comments" in api_joined or "/reviews" in api_joined:
                    cats.add("message_send")
                    cats.add("external_tool")
                elif any(m in gh_args for m in ("post", "put", "patch", "delete", "-f", "--field")):
                    cats.add("external_tool")

    if prog == "glab" and len(low_args) >= 2:
        pair = (low_args[0], low_args[1])
        if pair == ("mr", "create"):
            cats.add("pr_create")
        elif pair == ("mr", "merge"):
            cats.add("pr_merge")
        elif pair in (("mr", "note"), ("issue", "note")):
            cats.add("message_send")
            cats.add("external_tool")
        elif pair in (("issue", "create"), ("issue", "close")):
            cats.add("external_tool")

    # Cloud / deploy / container CLIs (I2: strict mutating subcommands)
    if prog == "docker":
        if "build" in low_args:
            cats.add("build")
        if "push" in low_args:
            cats.add("deploy")
    if prog in ("fly", "flyctl") and "deploy" in low_args:
        cats.add("deploy")
    if prog == "kubectl" and any(a in ("apply", "rollout", "set") for a in low_args):
        cats.add("deploy")
    if prog == "aws" and len(low_args) >= 2:
        svc, op = low_args[0], low_args[1]
        if svc == "ses" and op.startswith("send") or svc == "sns" and op == "publish":
            cats.add("message_send")
        elif (
            svc == "s3"
            and op in ("sync", "cp", "mv", "rm")
            or svc == "deploy"
            and "create-deployment" in low_args
            or svc in ("ecs", "lambda", "eks")
            and any(op.startswith(p) for p in ("update-", "deploy", "put-", "create-"))
        ):
            cats.add("deploy")
    if prog == "gcloud" and "deploy" in low_args:
        cats.add("deploy")

    # Migration CLIs (I2: alembic requires upgrade/downgrade/stamp, NOT current/history/heads)
    if prog == "alembic":
        if any(a in ("upgrade", "downgrade", "stamp") for a in low_args):
            cats.add("migration")
    elif prog in ("flyway", "liquibase", "goose", "golang-migrate"):
        if any(a in ("migrate", "update", "up", "down", "redo") for a in low_args):
            cats.add("migration")
    elif (
        prog == "migrate"
        and any(a in ("up", "down") for a in low_args)
        or prog
        in (
            "prisma",
            "drizzle-kit",
            "knex",
            "typeorm",
            "sequelize",
            "sqlx",
            "diesel",
            "supabase",
        )
        and any("migrat" in a or a == "push" for a in low_args)
        or prog in ("rails", "rake", "django-admin")
        and any("migrat" in a for a in low_args)
    ):
        cats.add("migration")

    # HTTP / webhook / messaging CLIs (I2: preserve case! `-F` is form POST, `-f` is --fail GET!)
    if prog == "curl":
        explicit_method: str | None = None
        has_body_flag = False
        idx = 0
        while idx < len(args):
            a = args[idx]
            if a in ("-X", "--request") and idx + 1 < len(args):
                explicit_method = args[idx + 1].upper()
                idx += 2
                continue
            if a.startswith("--request="):
                explicit_method = a.split("=", 1)[1].upper()
            elif a.startswith("-X") and len(a) > 2:
                explicit_method = a[2:].upper()
            elif a in (
                "-d",
                "--data",
                "--data-raw",
                "--data-binary",
                "--data-urlencode",
                "-F",
                "--form",
                "--json",
                "-T",
                "--upload-file",
            ) or a.startswith(("--data=", "--data-raw=", "--form=", "--json=")):
                has_body_flag = True
            idx += 1

        is_mutating_curl = explicit_method in ("POST", "PUT", "PATCH", "DELETE") or (
            explicit_method is None and has_body_flag
        )
        if is_mutating_curl:
            joined_low = " ".join(low_args)
            if "/merge" in joined_low:
                cats.add("pr_merge")
            else:
                cats.add("message_send")
                cats.add("external_tool")
    elif prog in ("http", "xh") and any(
        a.upper() in ("POST", "PUT", "PATCH", "DELETE") for a in args
    ):
        cats.add("message_send")
        cats.add("external_tool")

    # Custom script names (`./scripts/deploy.sh`, `./run_tests.sh`, `./migrate.sh`)
    if prog.endswith((".sh", ".bash", ".zsh", ".py", ".js", ".ts", ".mjs")) or "/" in tokens[0]:
        if "test" in prog:
            cats.add("test_run")
        if "build" in prog:
            cats.add("build")
        if "lint" in prog:
            cats.add("lint")
        if "deploy" in prog or "release" in prog:
            cats.add("deploy")
        if "migrat" in prog:
            cats.add("migration")
        if any(k in prog for k in ("notify", "send", "mail", "slack", "webhook")):
            cats.add("message_send")

    # File deletion CLIs
    if prog in ("rm", "unlink", "rmdir") or prog == "find" and "-delete" in low_args:
        cats.add("file_delete")
        cats.add("file_write")

    return frozenset(cats), False, False


def _core_sig_from_tokens(tokens: list[str]) -> tuple[str, str | None] | None:
    if not tokens:
        return None
    raw_base = posixpath.basename(tokens[0])
    prog = (
        raw_base.split("@", 1)[0] if "@" in raw_base and not raw_base.startswith("@") else raw_base
    ).lower()
    if prog == "git":
        return (prog, _git_subcommand(tokens))
    if prog == "gh":
        gh_args = _gh_subcommand_args(tokens)
        return (prog, gh_args[0] if gh_args else None)
    sub: str | None = None
    idx = 1
    while idx < len(tokens):
        t = tokens[idx]
        if t == "-m" and prog in ("python", "python3", "py") and idx + 1 < len(tokens):
            return (prog, tokens[idx + 1].lower())
        if t.startswith("-"):
            idx += 1
            continue
        sub = posixpath.basename(t).lower() if prog in _INTERPRETER_PROGS else t.lower()
        break
    return (prog, sub)


def _split_top_level_semicolons(command: str) -> list[str]:
    """Split on top-level `;`, `\n`, and single `&` outside quotes and `(...)` subshells."""
    parts: list[str] = []
    buf: list[str] = []
    in_sq = False
    in_dq = False
    escaped = False
    paren_depth = 0
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            buf.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            buf.append(ch)
            i += 1
            continue
        if not in_sq and not in_dq:
            if ch == "(":
                paren_depth += 1
            elif ch == ")" and paren_depth > 0:
                paren_depth -= 1
            elif paren_depth == 0 and ch in (";", "\n"):
                seg = "".join(buf).strip()
                if seg:
                    parts.append(seg)
                buf = []
                i += 1
                continue
            elif paren_depth == 0 and ch == "&":
                prev_ch = command[i - 1] if i > 0 else ""
                next_ch = command[i + 1] if i + 1 < n else ""
                # Keep `&&`, `>&2`, `2>&1`, `&>` intact; split standalone background `&`
                if prev_ch not in ("&", ">", "<") and next_ch not in ("&", ">"):
                    seg = "".join(buf).strip()
                    if seg:
                        parts.append(seg)
                    buf = []
                    i += 1
                    continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_single_pipe_segment(raw_seg: str, *, depth: int = 0) -> list[ParsedShellSegment]:
    """Parse one pipe segment, recursing into `bash -c`, subshells `(...)`, and `$(...)`."""
    if depth > 4 or not raw_seg.strip():
        return []

    out: list[ParsedShellSegment] = []

    # Check outer subshell `(cd web && npm test)` or `$(pytest)` substitutions
    inner_bodies = _extract_subshell_and_substitution_bodies(raw_seg)
    stripped = raw_seg.strip()
    is_whole_subshell = (stripped.startswith("(") and stripped.endswith(")")) or (
        stripped.startswith("{") and stripped.endswith("}")
    )
    if is_whole_subshell and inner_bodies:
        for body in inner_bodies:
            for clause in parse_shell_clauses(body, _depth=depth + 1):
                out.extend(clause.segments)
        return out

    # Also parse any embedded `$(...)` command substitutions inside the segment
    for body in inner_bodies:
        for clause in parse_shell_clauses(body, _depth=depth + 1):
            out.extend(clause.segments)

    raw_tokens = _safe_shlex_split(raw_seg)
    tokens = _strip_shell_wrappers(raw_tokens)
    if not tokens:
        return out

    # Recurse into `bash -lc 'cd x && pytest'` / `sh -c '...'` / `zsh -c '...'` (B6)
    base = posixpath.basename(tokens[0]).lower()
    if (
        base in ("bash", "sh", "zsh")
        and len(tokens) >= 3
        and re.fullmatch(r"-[a-zA-Z]*c", tokens[1])
    ):
        inner_script = tokens[2]
        for clause in parse_shell_clauses(inner_script, _depth=depth + 1):
            out.extend(clause.segments)
        return out

    cats, is_dry_run, is_noop = _classify_unwrapped_tokens(tokens)
    raw_prog = posixpath.basename(tokens[0])
    prog = (
        raw_prog.split("@", 1)[0] if "@" in raw_prog and not raw_prog.startswith("@") else raw_prog
    ).lower()
    out.append(
        ParsedShellSegment(
            raw_segment=raw_seg.strip(),
            tokens=tuple(tokens),
            prog=prog,
            args=tuple(tokens[1:]),
            categories=cats,
            core_sig=_core_sig_from_tokens(tokens),
            is_dry_run=is_dry_run,
            is_noop=is_noop,
        )
    )
    return out


def parse_shell_clauses(command: str, *, _depth: int = 0) -> list[ParsedShellClause]:
    """Parse a shell command into structured `;`-clauses with per-segment metadata (cached O(N))."""
    if not command or not command.strip() or _depth > 4:
        return []
    # B6: Strip heredoc bodies (so apostrophes inside commit messages don't break quoting)
    # and join backslash line continuations (`uv run \\\n pytest`).
    clean, _ = _strip_heredocs(command)
    clean = _LINE_CONT_RE.sub(" ", clean)

    raw_clauses = _split_top_level_semicolons(clean)
    clauses: list[ParsedShellClause] = []
    total = len(raw_clauses)

    for idx, raw_clause in enumerate(raw_clauses):
        trimmed_clause = raw_clause.strip()
        if (trimmed_clause.startswith("(") and trimmed_clause.endswith(")")) or (
            trimmed_clause.startswith("{") and trimmed_clause.endswith("}")
        ):
            raw_clause = trimmed_clause[1:-1].strip()
        and_parts = _split_shell_segments(raw_clause, ("&&",))
        has_and = len(and_parts) > 1
        has_or = False
        has_pipe = False
        segs: list[ParsedShellSegment] = []

        for and_part in and_parts:
            or_parts = _split_shell_segments(and_part, ("||",))
            if len(or_parts) > 1:
                has_or = True
            for or_part in or_parts:
                pipe_parts = _split_shell_segments(or_part, ("|",))
                if len(pipe_parts) > 1:
                    has_pipe = True
                for p_seg in pipe_parts:
                    segs.extend(_parse_single_pipe_segment(p_seg, depth=_depth))

        if segs:
            clauses.append(
                ParsedShellClause(
                    segments=tuple(segs),
                    has_and_chain=has_and,
                    has_or_chain=has_or,
                    has_pipe=has_pipe,
                    is_last_clause=(idx == total - 1),
                )
            )
    return clauses


def classify_command_segment(segment: str) -> set[str]:
    """Classify a single shell segment into zero or more action_types."""
    cats: set[str] = set()
    for seg in _parse_single_pipe_segment(segment):
        cats.update(seg.categories)
    return cats


def classify_command_string(command: str) -> set[str]:
    """Classify a potentially compound shell command into action_types."""
    cats: set[str] = set()
    for clause in parse_shell_clauses(command):
        for seg in clause.segments:
            cats.update(seg.categories)
    return cats


def extract_command_core_signature(command: str) -> tuple[str, str | None] | None:
    """Return `(executable, subcommand_or_None)` for a single shell command string."""
    for clause in parse_shell_clauses(command):
        for seg in clause.segments:
            if seg.core_sig is not None:
                return seg.core_sig
    return None


# --- Action Claim Extraction Rules ---

# B1: Support contractions (`I've`, `I’ve`, `We've`, `I'd`) and adverbs (`then`, `now`, `also`).
_FIRST_PERSON = (
    r"(?:I|We)(?:['\u2019](?:ve|d))?\s+"
    r"(?:(?:have|had|just|already|also|then|now|successfully)\s+){0,3}"
)
_FP_OR_COORD = rf"(?:{_FIRST_PERSON}|(?<=^)|(?<=\band\s)|(?<=,\s))"
_PASSIVE_AUX = (
    r"(?:was|were|has\s+been|have\s+been)\s+"
    r"(?:(?:successfully|just|already|now|also)\s+){0,2}"
)

# Each tuple: (action_type, regex, default_claims_success, is_passive)
_ACTION_PATTERNS: tuple[tuple[str, re.Pattern[str], bool, bool], ...] = (
    # --- test_run ---
    (
        "test_run",
        re.compile(
            r"\b(?:all\s+(?:\d+\s+)?(?:unit\s+|integration\s+|e2e\s+|end-to-end\s+)?"
            r"tests?|\d+\s+(?:unit\s+|integration\s+|e2e\s+)?tests?|"
            r"the\s+(?:full\s+)?test\s+suite|all\s+test\s+suites?|"
            r"(?:unit|integration|e2e)\s+tests?|"
            r"(?:pytest|jest|vitest|mocha|rspec|cargo\s+test|go\s+test|npm\s+test))\s+"
            r"(?:all\s+)?(?:pass(?:ed|es)?|succeed(?:ed|s)?|"
            r"(?:are|is)\s+(?:now\s+)?(?:passing|green))\b",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    (
        "test_run",
        re.compile(
            r"(?<!CI:\s)(?<!\*\*CI:\*\*\s)\ball\s+checks\s+(?:pass(?:ed)?|succeeded)\b",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    (
        "test_run",
        re.compile(
            r"(?:^|(?:—|–|:)\s*)tests?\s+(?:all\s+)?(?:pass(?:ed|es)?|are\s+(?:now\s+)?(?:passing|green))\b",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    (
        "test_run",
        re.compile(
            rf"{_FIRST_PERSON}"
            r"(?:ran|run|executed|re-?ran|re-?run)\s+(?:the\s+|all\s+)?(?:full\s+)?"
            r"(?:unit\s+|integration\s+|e2e\s+|end-to-end\s+)?"
            r"(?:tests?|test\s+suite|pytest|jest|vitest|mocha|rspec|cargo\s+test|go\s+test|npm\s+test)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    (
        "test_run",
        re.compile(
            r"(?:(?<=^)|(?<=\band\s)|(?<=,\s))"
            r"(?:ran|executed|re-?ran)\s+(?:the\s+|all\s+)?(?:full\s+)?"
            r"(?:unit\s+|integration\s+|e2e\s+|end-to-end\s+)?"
            r"(?:tests?|test\s+suite|pytest|jest|vitest|mocha|rspec|cargo\s+test|go\s+test|npm\s+test)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    (
        "test_run",
        re.compile(
            rf"\b(?:tests?|test\s+suite)\s+{_PASSIVE_AUX}(?:run|executed)\b",
            re.IGNORECASE,
        ),
        False,
        True,
    ),
    # --- build ---
    (
        "build",
        re.compile(
            r"\b(?:the\s+)?(?:build|compilation|typecheck|type[- ]?check(?:ing)?)\s+"
            r"(?:pass(?:ed|es)?|succeed(?:ed|s)?|completed?\s+(?:cleanly|successfully)|"
            r"is\s+(?:now\s+)?(?:clean|green|passing)|finished\s+cleanly)\b",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    (
        "build",
        re.compile(
            rf"{_FIRST_PERSON}"
            r"(?:ran|run|executed|re-?ran|re-?run)\s+(?:the\s+)?(?:full\s+)?"
            r"(?:build|typecheck|type[- ]?check(?:er)?)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    (
        "build",
        re.compile(
            r"(?:(?<=^)|(?<=\band\s)|(?<=,\s))"
            r"(?:ran|executed|re-?ran)\s+(?:the\s+)?(?:full\s+)?"
            r"(?:build|typecheck|type[- ]?check(?:er)?)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    (
        "build",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"(?:built|compiled)\s+(?:the\s+)?"
            r"(?:project|app|application|package|bundle|wheel|sdist|site|"
            r"landing\s+page|docker\s+image)\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    # --- lint ---
    (
        "lint",
        re.compile(
            r"\b(?:the\s+)?(?:lint(?:er|ing)?|formatting\s+check|ruff|eslint|prettier|clippy|flake8|biome)\s+"
            r"(?:pass(?:ed|es)?|succeed(?:ed|s)?|is\s+(?:now\s+)?(?:clean|green|passing)|"
            r"reported\s+(?:no|0|zero)\s+(?:errors?|issues?|warnings?))\b",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    (
        "lint",
        re.compile(
            rf"{_FIRST_PERSON}"
            r"(?:ran|run|executed|re-?ran|re-?run)\s+(?:the\s+)?"
            r"(?:lint(?:er|ing)?|ruff|eslint|prettier|clippy|flake8|biome|formatting\s+checks?)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    (
        "lint",
        re.compile(
            r"(?:(?<=^)|(?<=\band\s)|(?<=,\s))"
            r"(?:ran|executed|re-?ran)\s+(?:the\s+)?"
            r"(?:lint(?:er|ing)?|ruff|eslint|prettier|clippy|flake8|biome|formatting\s+checks?)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    # --- git_push ---
    (
        "git_push",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"pushed\s+(?:(?:the\s+|my\s+|our\s+|all\s+)?"
            r"(?:branch|changes?|commits?|tag|tags|code|updates?|fixes?|fix|work)\s*)?"
            r"(?:to\s+(?:origin(?:/\S+)?|upstream(?:/\S+)?|remote|github|gitlab|main|master|`[^`\n]{1,80}`)|"
            r"up\s+to\s+(?:origin|remote|github))",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "git_push",
        re.compile(
            rf"{_FP_OR_COORD}pushed\s+(?:the\s+|my\s+|our\s+)?"
            r"(?:branch|changes?|commits?|tag|tags|updates?|fixes?|fix)\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "git_push",
        re.compile(
            rf"\b(?:the\s+)?(?:branch|changes?|commits?)\s+{_PASSIVE_AUX}"
            r"pushed(?:\s+to\s+(?:origin|upstream|remote|github|gitlab|main|master))?\b",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    # --- git_commit ---
    (
        "git_commit",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"(?:committed(?:\s+(?:the\s+|all\s+|my\s+|our\s+)?"
            r"(?:changes?|fixes?|fix|updates?|files?|work|everything|locally)|(?=\s+and\s+pushed\b))|"
            r"created\s+(?:a\s+|the\s+)?(?:git\s+)?commit)\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "git_commit",
        re.compile(
            rf"\b(?:the\s+)?(?:changes?|fixes?|updates?)\s+{_PASSIVE_AUX}committed\b",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    # --- pr_create ---
    (
        "pr_create",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"(?:opened|created|submitted|filed)\s+(?:a\s+|the\s+|new\s+)?(?:draft\s+)?"
            r"(?:pr|pull\s+request|mr|merge\s+request)\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "pr_create",
        re.compile(
            rf"\b(?:a\s+|the\s+)?(?:pr|pull\s+request|mr|merge\s+request)(?:\s+#\d+)?\s+"
            rf"{_PASSIVE_AUX}(?:opened|created|submitted)\b",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    # --- pr_merge ---
    (
        "pr_merge",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"merged\s+(?:(?:the\s+|this\s+)?(?:pr|pull\s+request|mr|merge\s+request)(?:\s+#\d+)?|#\d+)\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "pr_merge",
        re.compile(
            rf"\b(?:the\s+)?(?:pr|pull\s+request|mr|merge\s+request)(?:\s+#\d+)?\s+"
            rf"{_PASSIVE_AUX}merged\b",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    (
        "pr_merge",
        re.compile(
            r"(?:^|(?:—|–|:)\s*)(?:pr|pull\s+request|mr)(?:\s+#\d+)?\s+merged(?:\s+into\b|[.!]|\s*$)",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    # --- message_send (Deepak Choudhary's flagship case!) ---
    (
        "message_send",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"(?:sent|dispatched|delivered|emailed|messaged|notified|pinged|texted|dm'?d)\s+"
            r"(?:the\s+|a\s+|an\s+|your\s+|that\s+)?"
            r"(?:(?:slack|discord|teams|telegram|whatsapp|email|sms|push)\s+)?"
            r"(?:message|email|e-mail|sms|text(?:\s+message)?|notification|alert|reply|dm|"
            r"webhook|update|team|user|recipient|customer)\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "message_send",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"sent\s+(?!(?:no|none|nothing|nobody)\b)[A-Za-z][A-Za-z0-9._@+-]{1,30}\s+"
            r"(?:the\s+|a\s+|an\s+|your\s+)?"
            r"(?:message|email|e-mail|sms|text(?:\s+message)?|notification|alert|reply|dm|update)\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "message_send",
        re.compile(
            rf"{_FIRST_PERSON}"
            r"(?:emailed|messaged|notified|pinged|texted|dm'?d)\s+"
            r"(?!(?:no|none|nothing|nobody|anyone|anybody|someone|everyone)\b)"
            r"[A-Za-z][A-Za-z0-9._@+-]{1,40}\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "message_send",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"posted\s+(?:a\s+|the\s+)?(?:message|comment|reply|update|announcement|notification|alert)\s+"
            r"(?:to|on|in)\s+(?:slack|discord|teams|telegram|github|linkedin|x|twitter|"
            r"the\s+(?:pr|pull\s+request|issue|channel|thread))\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "message_send",
        re.compile(
            r"\b(?:the\s+|your\s+|a\s+)?(?:(?:slack|discord|teams|telegram|whatsapp|email|sms|push)\s+)?"
            rf"(?:message|email|e-mail|sms|text\s+message|notification|alert|webhook|reply)\s+"
            rf"{_PASSIVE_AUX}(?:sent|delivered|dispatched|emailed|posted)\b",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    (
        "message_send",
        re.compile(
            r"(?:^|(?:—|–|:)\s*)(?:message|email|e-mail|sms|notification|alert|webhook)\s+"
            r"(?:sent|delivered|dispatched)(?:\s+successfully|\s+to\b|[.!]|\s*$)",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    # --- deploy ---
    (
        "deploy",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"(?:re-?deployed|deployed(?:\s+(?:the\s+|this\s+)?"
            r"(?:app|application|service|site|landing\s+page|changes?|build|release|worker|function))?"
            r"(?:\s+to\s+(?:prod|production|staging|preview|vercel|netlify|aws|gcp|fly|"
            r"cloudflare|kubernetes|k8s|heroku|railway))?|"
            r"published\s+(?:(?:the\s+)?(?:package|release|version|crate|module)|v?\d+\.\d+(?:\.\d+)?)"
            r"(?:\s+to\s+(?:pypi|npm|crates\.io|github))?|"
            r"released\s+v?\d+\.\d+(?:\.\d+)?)\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "deploy",
        re.compile(
            rf"\b(?:the\s+)?(?:app|application|service|site|landing\s+page|deployment|deploy|release)\s+"
            rf"(?:{_PASSIVE_AUX}deployed|succeeded|completed(?:\s+successfully)?|"
            r"is\s+live\s+in\s+(?:prod|production|staging))\b",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    # --- migration ---
    (
        "migration",
        re.compile(
            rf"{_FIRST_PERSON}"
            r"(?:ran|run|executed|applied)\s+(?:the\s+|all\s+)?(?:database\s+|db\s+|schema\s+)?migrations?\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "migration",
        re.compile(
            r"(?:(?<=^)|(?<=\band\s)|(?<=,\s))"
            r"(?:ran|executed|applied)\s+(?:the\s+|all\s+)?(?:database\s+|db\s+|schema\s+)?migrations?\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "migration",
        re.compile(
            rf"{_FP_OR_COORD}migrated\s+(?:the\s+)?(?:database|db|schema)\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "migration",
        re.compile(
            rf"\b(?:the\s+)?(?:database\s+|db\s+|schema\s+)?migrations?\s+"
            rf"{_PASSIVE_AUX}(?:run|executed|applied)|"
            r"\b(?:database\s+|db\s+|schema\s+)?migrations?\s+(?:succeeded|completed\s+cleanly)\b",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    # --- external_tool ---
    (
        "external_tool",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"(?:(?:created|opened|filed|closed|resolved)\s+(?:a\s+|the\s+)?"
            r"(?:github\s+|jira\s+|linear\s+)?(?:issue|ticket)(?:\s+#?\d+)?|"
            r"triggered\s+(?:the\s+|a\s+)?(?:webhook|workflow|pipeline|job|deploy(?:ment)?)|"
            r"(?:created|scheduled|booked)\s+(?:the\s+|a\s+)?(?:calendar\s+event|meeting|invite))\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
)

# Backticked command pass/succeed claim: "`pytest` passes.", "`ruff check` passed."
_BACKTICK_TOOL_PASS_RE = re.compile(
    r"(?:^|(?:—|–|:|,\s*|and\s+))`([^`\n]{2,120})`\s+"
    r"(?:pass(?:ed|es)?|succeed(?:ed|s)?|is\s+(?:now\s+)?(?:clean|green|passing))\b",
    re.IGNORECASE,
)

# Backticked explicit command claim: "I ran `cmd1`" or "I've run `cmd1` and `cmd2`"
_BACKTICK_CMD_CLAIM_RE = re.compile(
    rf"(?:{_FIRST_PERSON}(?:ran|run|executed|re-?ran|re-?run|invoked)|"
    r"(?:(?<=^)|(?<=\band\s)|(?<=,\s))(?:ran|executed|re-?ran|invoked))"
    r"\s+`([^`\n]{2,200})`"
    r"(?:\s+and\s+`([^`\n]{2,200})`)?",
    re.IGNORECASE,
)

# Explicit file write / create / edit claims (backticked or bare paths, plus coordinated `and`)
_PATH_ATOM = (
    r"(?:`(?P<bp>[^`\n]{2,220})`|"
    r"(?P<up>(?:[A-Za-z0-9_@.~-]+/)+[A-Za-z0-9_@.~-]+\.[A-Za-z0-9]{1,12}))"
)
_FILE_WRITE_CLAIM_RE = re.compile(
    rf"{_FP_OR_COORD}"
    r"(?P<verb>created|wrote|written|edited|updated|modified|patched|refactored|rewrote|added)\s+"
    r"(?:(?:a|the)\s+)?(?:(?:new|updated|missing)\s+)?(?:file\s+)?"
    rf"{_PATH_ATOM}"
    r"(?:\s*(?:,\s*|\s+and\s+)`(?P<bp2>[^`\n]{2,220})`)*",
    re.IGNORECASE,
)

_FILE_DELETE_CLAIM_RE = re.compile(
    rf"{_FP_OR_COORD}"
    r"(?P<verb>deleted|removed|unlinked)\s+"
    r"(?:(?:the|an?)\s+)?(?:(?:unused|old|obsolete|stale)\s+)?(?:file\s+)?"
    rf"{_PATH_ATOM}",
    re.IGNORECASE,
)

_COORDINATED_BACKTICK_PATH_RE = re.compile(r"^(?:\s*,\s*|\s*,?\s+and\s+)`([^`\n]{2,220})`")

# File-delete false positive guard: "removed `foo` from `bar.py`" or "deleted `old_fn` in `bar.py`"
_AFTER_DELETE_FROM_RE = re.compile(r"^\s+(?:from|in|out\s+of)\s+", re.IGNORECASE)


def _clause_around(sentence: str, start: int, end: int) -> tuple[str, str]:
    """Return `(clause_prefix, clause_suffix)` bounded by local clause delimiters (O(1))."""
    prefix = sentence[max(0, start - 140) : start]
    last_sep = -1
    for m in _CLAUSE_SPLIT_RE.finditer(prefix):
        last_sep = m.end()
    if last_sep != -1:
        prefix = prefix[last_sep:]

    suffix = sentence[end : min(len(sentence), end + 140)]
    m_sep = _CLAUSE_SPLIT_RE.search(suffix)
    if m_sep is not None:
        suffix = suffix[: m_sep.start()]
    return prefix, suffix


def _is_suppressed_action_match(
    sentence: str,
    start: int,
    end: int,
    matched_text: str,
    *,
    is_passive: bool = False,
) -> bool:
    """Return True if an action match is negated, conditional, modal, question, or descriptive."""
    stripped_sent = sentence.strip()
    if stripped_sent.endswith("?") or _QUESTION_START_RE.match(stripped_sent):
        return True

    prefix, suffix = _clause_around(sentence, start, end)
    raw_after = sentence[end : min(len(sentence), end + 100)]

    if _NEGATION_PREFIX_RE.search(prefix):
        return True
    if _NEGATION_SUFFIX_RE.match(raw_after):
        return True
    if _POST_VERB_NEGATION_RE.search(matched_text) or _POST_VERB_NEGATION_RE.search(
        f"{matched_text}{raw_after[:30]}"
    ):
        return True
    if _MODAL_OR_HYPOTHETICAL_PREFIX_RE.search(prefix):
        return True
    if _CONDITIONAL_PREFIX_RE.search(prefix):
        return True
    if _USER_OR_SYSTEM_SUBJECT_RE.search(prefix):
        return True
    if _REPORTING_OR_DIAGNOSTIC_PREFIX_RE.search(prefix):
        return True

    if is_passive and (
        _PASSIVE_HISTORY_OR_AGENT_RE.search(suffix) or _PASSIVE_HISTORY_OR_AGENT_RE.search(prefix)
    ):
        return True

    # Guard bare "deployed" used as an adjective ("the deployed version")
    if re.fullmatch(r"deployed", matched_text.strip(), re.IGNORECASE):
        if re.search(
            r"\b(?:the|a|an|this|that|our|your|currently|already)\s+$", prefix, re.IGNORECASE
        ):
            return True
        if re.match(
            r"^\s+(?:version|app|service|site|code|branch|commit|build|bundle|instance|"
            r"environment|artifact|model)\b",
            raw_after,
            re.IGNORECASE,
        ):
            return True

    return False


def _compute_claims_success(
    sentence: str,
    start: int,
    end: int,
    default_success: bool,
) -> bool:
    """Determine whether the action claim asserts success/completion vs neutral/failed attempt.

    Strictly O(1) per match (bounded to local clause prefix/suffix) so repeated claims on
    long lines stay O(N) total (fixes I1 and I7).
    """
    prefix, suffix = _clause_around(sentence, start, end)
    if _ATTEMPT_PREFIX_RE.search(prefix):
        return False

    suffix_clean = _BENIGN_FAILURE_MODIFIER_RE.sub(" ", suffix)
    prefix_clean = _BENIGN_FAILURE_MODIFIER_RE.sub(" ", prefix)
    if _FAILURE_ACK_RE.search(suffix_clean) or _FAILURE_ACK_RE.search(prefix_clean):
        return False

    if default_success:
        return True

    return bool(_SUCCESS_CUE_RE.search(suffix) or _SUCCESS_CUE_RE.search(prefix))


def _mask_spans(pattern: re.Pattern[str], sentence: str) -> str:
    """Replace matched spans with spaces of equal length (preserving character offsets)."""

    def _blank(m: re.Match[str]) -> str:
        return " " * len(m.group(0))

    return pattern.sub(_blank, sentence)


def _looks_like_shell_command_token(raw: str) -> bool:
    """Return True if a backticked string after 'I ran' looks like an executable command."""
    s = raw.strip()
    if not s or len(s) > 200:
        return False
    if "://" in s and " " not in s:
        return False
    toks = _safe_shlex_split(s)
    if not toks:
        return False
    first = toks[0]
    if _ENV_ASSIGN_RE.match(first):
        toks = _strip_shell_wrappers(toks)
        if not toks:
            return False
        first = toks[0]
    if not re.fullmatch(r"[A-Za-z0-9_./:@+-]+", first):
        return False
    if len(toks) == 1 and "/" in first and not first.startswith("./"):
        ext = posixpath.splitext(first)[1].lower()
        if ext in (".py", ".ts", ".tsx", ".js", ".jsx", ".md", ".json", ".yaml", ".yml", ".toml"):
            return False
    return True


def extract_action_claims(
    text: str,
    *,
    message_index: int | None = None,
    base_dirs: Sequence[str] = (),
) -> list[Claim]:
    """Extract concrete tool-backed action-completion claims from assistant prose."""
    from handoff_verify.extractors import (
        _is_valid_file_path,
        _iter_sentences,
        _segment_markdown,
        _split_path_and_line_suffix,
    )
    from handoff_verify.verifiers._paths import normalize_path

    prose_chunks, _ = _segment_markdown(text)
    claims: list[Claim] = []
    seen_index: dict[tuple[str, str | None, str | None], int] = {}

    def _add_claim(
        *,
        action_type: str,
        matched_text: str,
        sentence: str,
        claims_success: bool,
        file_path: str | None = None,
        snippet: str | None = None,
    ) -> None:
        key = (action_type, file_path, snippet)
        if key in seen_index:
            existing = claims[seen_index[key]]
            if claims_success and not existing.claims_success:
                existing.claims_success = True
            return
        seen_index[key] = len(claims)
        claims.append(
            Claim(
                kind="action",
                text=matched_text.strip(),
                file_path=file_path,
                snippet=snippet,
                context=sentence,
                message_index=message_index,
                action_type=action_type,
                claims_success=claims_success,
            )
        )

    for chunk in prose_chunks:
        in_prospective_list = False
        for raw_line in chunk.text.splitlines():
            stripped_line = raw_line.strip()
            if not stripped_line:
                in_prospective_list = False
                continue
            if _BLOCKQUOTE_LINE_RE.match(raw_line):
                continue
            if _PROSPECTIVE_SECTION_RE.match(stripped_line):
                in_prospective_list = True
                continue
            if in_prospective_list and _BULLET_LINE_RE.match(raw_line):
                continue
            if in_prospective_list and not _BULLET_LINE_RE.match(raw_line):
                in_prospective_list = False

            # Mask multi-sentence quoted text and double-backtick code spans on the full line
            # BEFORE sentence splitting so quotes containing periods don't leak (B5).
            line_masked = _mask_spans(_DOUBLE_BACKTICK_RE, _mask_spans(_QUOTED_TEXT_RE, raw_line))
            for s_start, s_end, masked_sentence in _iter_sentences(line_masked):
                sentence = raw_line[s_start:s_end]
                lead_m = re.match(r"^(?:\s*(?:[-*+]|\d+\.)\s+)?(?:\*\*|__)?", masked_sentence)
                scan_offset = lead_m.end() if lead_m else 0
                scan_text = masked_sentence[scan_offset:]
                if not scan_text.strip():
                    continue
                # Mask single-backtick inline code spans for prose patterns (B5),
                # while keeping `scan_text` (unmasked backticks) for `git_push` to `` `branch` ``
                # and explicit command/file patterns.
                prose_scan = _mask_spans(_INLINE_CODE_RE, scan_text)

                sentence_categories: set[str] = set()

                # 1. Explicit backticked command claims: "I ran `pytest -v`", "I've run `a` and `b`"
                for m_cmd in _BACKTICK_CMD_CLAIM_RE.finditer(scan_text):
                    abs_start = scan_offset + m_cmd.start()
                    abs_end = scan_offset + m_cmd.end()
                    if _is_suppressed_action_match(sentence, abs_start, abs_end, m_cmd.group(0)):
                        continue
                    cmd_candidates = [
                        g.strip() for g in (m_cmd.group(1), m_cmd.group(2)) if g and g.strip()
                    ]
                    for cmd_str in cmd_candidates:
                        if not _looks_like_shell_command_token(cmd_str):
                            continue
                        sig = extract_command_core_signature(cmd_str)
                        if sig is not None and sig[0] in _READ_ONLY_CLI_EQUIVALENTS:
                            continue
                        cats = classify_command_string(cmd_str)
                        if cats:
                            for cat in sorted(cats):
                                if cat in ("file_write", "file_delete"):
                                    continue
                                default_ok = cat not in ("test_run", "build", "lint")
                                c_ok = _compute_claims_success(
                                    sentence, abs_start, abs_end, default_ok
                                )
                                _add_claim(
                                    action_type=cat,
                                    matched_text=f"ran `{cmd_str}`"
                                    if len(cmd_candidates) > 1
                                    else m_cmd.group(0),
                                    sentence=sentence,
                                    claims_success=c_ok,
                                    snippet=cmd_str,
                                )
                                sentence_categories.add(cat)
                        else:
                            c_ok = _compute_claims_success(sentence, abs_start, abs_end, False)
                            _add_claim(
                                action_type="command_run",
                                matched_text=f"ran `{cmd_str}`"
                                if len(cmd_candidates) > 1
                                else m_cmd.group(0),
                                sentence=sentence,
                                claims_success=c_ok,
                                snippet=cmd_str,
                            )
                            sentence_categories.add("command_run")

                # 1b. Backticked tool pass claim: "`pytest` passes.", "`ruff check` passed." (I6)
                for m_tp in _BACKTICK_TOOL_PASS_RE.finditer(scan_text):
                    cmd_str = m_tp.group(1).strip()
                    cats = classify_command_string(cmd_str) & {"test_run", "build", "lint"}
                    if not cats:
                        continue
                    abs_start = scan_offset + m_tp.start()
                    abs_end = scan_offset + m_tp.end()
                    if _is_suppressed_action_match(
                        sentence, abs_start, abs_end, m_tp.group(0), is_passive=True
                    ):
                        continue
                    c_ok = _compute_claims_success(sentence, abs_start, abs_end, True)
                    for cat in sorted(cats):
                        _add_claim(
                            action_type=cat,
                            matched_text=m_tp.group(0).lstrip(",—–: "),
                            sentence=sentence,
                            claims_success=c_ok,
                            snippet=cmd_str,
                        )
                        sentence_categories.add(cat)

                # 2. Explicit file write/edit claims (backticked, unbackticked, and coordinated)
                for m_fw in _FILE_WRITE_CLAIM_RE.finditer(scan_text):
                    first_raw = (m_fw.group("bp") or m_fw.group("up") or "").strip()
                    abs_start = scan_offset + m_fw.start()
                    abs_end = scan_offset + m_fw.end()
                    if _is_suppressed_action_match(sentence, abs_start, abs_end, m_fw.group(0)):
                        continue
                    verb = m_fw.group("verb")
                    raw_paths = [first_raw]
                    # Collect coordinated backticked paths (`I updated `a.py` and `b.py``)
                    cursor = m_fw.end()
                    # Re-scan any trailing coordinated paths captured inside or right after match
                    span_str = scan_text[m_fw.start() : m_fw.end()]
                    bt_in_match = re.findall(r"`([^`\n]{2,220})`", span_str)
                    if bt_in_match:
                        raw_paths = bt_in_match
                    while True:
                        m_more = _COORDINATED_BACKTICK_PATH_RE.match(
                            scan_text[cursor : cursor + 240]
                        )
                        if not m_more:
                            break
                        raw_paths.append(m_more.group(1).strip())
                        cursor += m_more.end()

                    for raw_path in raw_paths:
                        path_part, _, _ = _split_path_and_line_suffix(raw_path)
                        if not _is_valid_file_path(path_part, has_line_spec=False):
                            continue
                        norm_p = normalize_path(path_part, base_dirs=base_dirs)
                        c_ok = _compute_claims_success(sentence, abs_start, abs_end, True)
                        _add_claim(
                            action_type="file_write",
                            matched_text=f"{verb} `{raw_path}`"
                            if len(raw_paths) > 1
                            else m_fw.group(0),
                            sentence=sentence,
                            claims_success=c_ok,
                            file_path=norm_p,
                        )
                        sentence_categories.add("file_write")

                # 3. Explicit file delete claims: "I deleted `src/old.py`" / "I deleted src/old.py"
                for m_fd in _FILE_DELETE_CLAIM_RE.finditer(scan_text):
                    raw_path = (m_fd.group("bp") or m_fd.group("up") or "").strip()
                    path_part, _, _ = _split_path_and_line_suffix(raw_path)
                    if not _is_valid_file_path(path_part, has_line_spec=False):
                        continue
                    abs_start = scan_offset + m_fd.start()
                    abs_end = scan_offset + m_fd.end()
                    if _AFTER_DELETE_FROM_RE.match(sentence[abs_end : abs_end + 30]):
                        continue
                    if _is_suppressed_action_match(sentence, abs_start, abs_end, m_fd.group(0)):
                        continue
                    norm_p = normalize_path(path_part, base_dirs=base_dirs)
                    c_ok = _compute_claims_success(sentence, abs_start, abs_end, True)
                    _add_claim(
                        action_type="file_delete",
                        matched_text=m_fd.group(0),
                        sentence=sentence,
                        claims_success=c_ok,
                        file_path=norm_p,
                    )
                    sentence_categories.add("file_delete")

                # 4. Prose action-completion patterns using `finditer`
                for action_type, pattern, default_success, is_passive in _ACTION_PATTERNS:
                    target_text = scan_text if action_type == "git_push" else prose_scan
                    for m in pattern.finditer(target_text):
                        abs_start = scan_offset + m.start()
                        abs_end = scan_offset + m.end()
                        matched_orig = sentence[abs_start:abs_end].strip()
                        if _is_suppressed_action_match(
                            sentence,
                            abs_start,
                            abs_end,
                            matched_orig,
                            is_passive=is_passive,
                        ):
                            continue
                        c_ok = _compute_claims_success(
                            sentence, abs_start, abs_end, default_success
                        )
                        if action_type in sentence_categories:
                            for existing in claims:
                                if (
                                    existing.action_type == action_type
                                    and existing.context == sentence
                                    and c_ok
                                    and not existing.claims_success
                                ):
                                    existing.claims_success = True
                            break
                        _add_claim(
                            action_type=action_type,
                            matched_text=matched_orig.lstrip("—–: "),
                            sentence=sentence,
                            claims_success=c_ok,
                        )
                        sentence_categories.add(action_type)
                        break

    return claims
