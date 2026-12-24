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
  recommendations, questions, third-person subjects ("This PR refactored...,
  added `a.py`", "Commit abc123 updated...", "Alice opened..."), historical
  passive reports ("was merged yesterday by Bob", "root cause: ..."), and
  honest partial-failure reports ("9 tests passed, but 2 failed").
- Every regex and clause scan is bounded/linear (ReDoS-free, O(N)).
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Sequence
from dataclasses import dataclass

from handoff_verify.models import Claim
from handoff_verify.parsers._common import _safe_shlex_split, _strip_heredocs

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
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+(?:\[[xX ]\]\s+)?")
_PROSPECTIVE_SECTION_RE = re.compile(
    r"^(?:(?:#{1,6}\s+)|(?:[-*+]\s+))?(?:\*\*)?(?:"
    r"follow[- ]?ups?|next\s+steps?|todos?|future\s+work|remaining\s+work|"
    r"suggested\s+(?:changes?|follow[- ]?ups?|next\s+steps?)|"
    r"recommended\s+(?:next\s+steps?|actions?)|recommendations?|"
    r"how\s+to\s+(?:run|test|verify|deploy|use)|"
    r"proposed\s+(?:plan|changes?)|release\s+plan|verification\s+plan|"
    r"not\s+(?:verified|checked|run|tested|executed)|unverified|skipped|"
    r"what\s+(?:i|we)\s+(?:did\s+not|didn't)\s+(?:verify|check|run|test)"
    r")(?:\s*:)?(?:\*\*)?\s*:?\s*$",
    re.IGNORECASE,
)

# Mask double-quoted / curly-quoted spans and inline code spans (double then single backticks).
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
    r"ensure(?:\s+that)?|make\s+sure(?:\s+that)?|verify(?:\s+that)?|confirm(?:\s+that)?|check\s+that|"
    r"requires?\s+that|"
    r"hypothetically|for\s+example|e\.g\.|for\s+instance|such\s+as|example\s*:|"
    r"whether|expect(?:ed|ing)?\s+to|supposed\s+to|waiting\s+(?:for|to)|"
    r"before\s+(?:merging|pushing|deploying|releasing|committing|sending)"
    r")\b",
    re.IGNORECASE,
)

_CONDITIONAL_PREFIX_RE = re.compile(
    r"\b(?:if|when|whenever|once|until|unless|assuming|suppose|provided\s+that|"
    r"in\s+case|after\s+(?:you|we|it|they|all\s+ci|ci|github|vercel|merge|merging))\b",
    re.IGNORECASE,
)

_REPORTING_OR_DIAGNOSTIC_PREFIX_RE = re.compile(
    r"(?:\b(?:"
    r"shows?|showed|says?|said|asserts?|asserted|checks?|verifies|"
    r"indicates?|indicated|logs?|logged|reports?|reported|prints?|printed|"
    r"claims?|claimed|states?|stated|mentions?|mentioned|proves?|proved|"
    r"flags?\s+(?:phrases?|claims?|text)"
    r")\s+(?:that\s+)?$|"
    r"\b(?:root\s+cause|bug|cause|symptom|finding|regression)\s*:\s*|"
    r"\b(?:make|update|fix|change|edit|refactor|adjust|modify|configure|set|ensure|keep)\b[^,.;]{0,60}\bso\s+$)",
    re.IGNORECASE,
)

_PASSIVE_HISTORY_OR_AGENT_RE = re.compile(
    r"\b(?:"
    r"by\s+(?:[A-Z][a-z]+|someone|another|a\s+user|the\s+(?:user|team|author|bot|ci|workflow|"
    r"pipeline|system|cron|caller|client|service))|"
    r"yesterday|last\s+(?:week|month|year|night)|"
    r"(?:\d+|two|three|several|a\s+few)\s+(?:days?|weeks?|months?|hours?)\s+ago|"
    r"earlier\s+this\s+(?:week|month)|previously|historically|originally|"
    r"before\s+(?:the\s+(?:commit|change|fix|release|deploy|migration)|"
    r"(?:i|we)\s+(?:started|began|arrived|ran|touched))|"
    r"in\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)"
    r")\b",
    re.IGNORECASE,
)

_USER_OR_SYSTEM_SUBJECT_RE = re.compile(
    r"\b(?:"
    r"you|the\s+user|a\s+user|users|someone|they|she|he|the\s+caller|the\s+client|"
    r"the\s+(?:function|method|handler|endpoint|service|worker|script|hook|workflow|"
    r"pipeline|job|test|cli|tool|app|server|agent|assistant|bot|voice\s+assistant|"
    r"webhook|cron|trigger|action|command|module|class|component|library|package|pr|commit|log)|"
    r"this\s+(?:function|method|handler|endpoint|service|worker|script|hook|workflow|"
    r"pipeline|job|test|cli|tool|app|server|agent|assistant|bot|webhook|pr|commit|change|fix)|"
    r"ci|github\s+actions|vercel|netlify|circleci|jenkins|gitlab\s+ci|dependabot"
    r")\s+(?:has\s+|have\s+|had\s+|just\s+|already\s+|automatically\s+|also\s+)?$",
    re.IGNORECASE,
)

# B5: Sentence-level third-person subject detector so coordinated verbs inherit subject!
_IMPLIED_FP_START_VERBS: frozenset[str] = frozenset(
    {
        "ran",
        "executed",
        "reran",
        "built",
        "compiled",
        "pushed",
        "committed",
        "opened",
        "created",
        "submitted",
        "filed",
        "merged",
        "sent",
        "dispatched",
        "delivered",
        "emailed",
        "messaged",
        "notified",
        "pinged",
        "texted",
        "posted",
        "deployed",
        "redeployed",
        "published",
        "released",
        "applied",
        "migrated",
        "updated",
        "edited",
        "modified",
        "wrote",
        "patched",
        "refactored",
        "rewrote",
        "added",
        "deleted",
        "removed",
        "unlinked",
        "closed",
        "resolved",
        "triggered",
        "scheduled",
        "booked",
        "fixed",
        "verified",
        "confirmed",
        "successfully",
        "done",
        "tests",
        "all",
        "the",
        "pr",
        "lint",
        "build",
        "typecheck",
        "message",
        "email",
        "ruff",
        "pytest",
        "eslint",
        "prettier",
        "migrations",
    }
)

_THIRD_PERSON_SENTENCE_START_RE = re.compile(
    r"^(?:"
    r"(?:this|the)\s+(?:pr|pull\s+request|mr|commit|change|patch|fix|diff|branch|"
    r"function|method|handler|endpoint|service|worker|script|hook|workflow|pipeline|job|bot|user|"
    r"(?:earlier|previous|prior)\s+(?:session|agent|run|pr|commit|step))\b|"
    r"commit\s+[0-9a-f]{4,40}\b|"
    r"pr\s+#\d+\s+(?:refactored|fixed|updated|added|removed|deleted|changed|introduced|merged\s+by)\b|"
    r"(?:she|he|they|you|someone|the\s+user|a\s+user|the\s+author)\s+(?:also\s+|just\s+|already\s+)?|"
    r"(?:ci|github\s+actions|vercel|netlify|dependabot)\b"
    r")",
    re.IGNORECASE,
)

_PROPER_NAME_SUBJECT_RE = re.compile(
    r"^([A-Z][a-z]{1,20})\s+(?:also\s+|just\s+|already\s+|has\s+|had\s+)?"
    r"(?:opened|created|merged|pushed|committed|deployed|sent|emailed|updated|edited|fixed|"
    r"added|removed|deleted|ran|built|wrote|refactored|closed|filed|reviewed|approved)\b"
)

_BENIGN_FAILURE_MODIFIER_RE = re.compile(
    r"(?:\bafter\s+(?:(?:I|we)\s+)?(?:fix(?:ed|ing)|resolv(?:ed|ing)|patch(?:ed|ing)|"
    r"correct(?:ed|ing)|updat(?:ed|ing))\b[^.;,]{0,60}|"
    r"\b(?:0|zero|no|without(?:\s+any)?)\s+(?:errors?|failures?|failing\s+tests?|issues?)\b|"
    r"\b(?:failing|failed|error|timeout)\s+"
    r"(?:import|test|tests|check|case|cases|spec|handler|handling|message|path|code|branch|guard|config|value)\b|"
    r"\b(?:the|a|an)\s+(?:timeout|error|failure)\s+(?:is|are|was|were)\s+(?:fixed|gone|resolved)\b|"
    r"\b(?:errors?|failures?)\s+(?:are|is)\s+(?:gone|fixed|resolved)\b|"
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

# B1 / R3-B5 / R4-B4 / R5-B4: Partial-failure / exception acknowledgement
_PARTIAL_FAILURE_EXCEPT_RE = re.compile(
    r"(?:^|(?<!and\s))\b(?:except(?:\s+for)?|aside\s+from|apart\s+from|other\s+than)\s+"
    r"(?:the\s+|for\s+)?"
    r"(?:`[^`\n]{1,80}`|test_[A-Za-z0-9_]+|"
    r"(?:\d+|one|two|three|four|five|a\s+few|some|known|pre-?existing|"
    r"flaky|network|unrelated)\b|"
    r"[A-Za-z0-9_-]+(?:\s+[A-Za-z0-9_-]+){0,3}\s+(?:tests?|suites?|specs?|cases?)\b)|"
    r"\bafter\s+(?:(?:i|we)\s+)?exclud(?:ed|ing)\b",
    re.IGNORECASE,
)

_PARTIAL_FRACTION_RE = re.compile(
    r"\b(\d+)\s*(?:/|of)\s*(\d+)\s+(?:(?:unit|integration|e2e)\s+)?tests?\b",
    re.IGNORECASE,
)

# Explicit test-failure admissions that win over veto words like `handler`/`request`/`previously`
_EXPLICIT_TEST_FAILURE_FOLLOW_RE = re.compile(
    r"(?:"
    r"(?<!previously\s)(?<!earlier\s)\b(?:\d+|one|two|three|four|five)\s+"
    r"(?:tests?|cases?|specs?)\s+(?:still\s+)?fail(?:ed|s|ing)?\b"
    r"(?!\s+(?:to\b|earlier\b))|"
    r"\b(?:\d+|one|two|three|four|five)\s+are\s+(?:still\s+)?failing\b|"
    r"\bthe\s+(?:other|remaining)\s+(?:\d+|one|two|three|four|five)\b"
    r"[^.\n]{0,20}\bfail(?:ed|s|ing)?\b|"
    r"^\s*(?:[-*+]\s+)?[1-9]\d*\s+failed\b|"
    r"`(?:tests?/[^`\n]{1,80}|test_[^`\n]{1,80})`\s+(?:still\s+)?fail(?:ed|s|ing)\b|"
    r"\b(?:full\s+suite|suite)\s+has\s+[1-9]\d*\s+fail(?:ure|ures)?\b"
    r")",
    re.IGNORECASE,
)

_FOLLOW_PAST_RESOLVED_RE = re.compile(
    r"\b(?:now\s+pass(?:es|ing)?|(?:are|were|is)\s+(?:now\s+)?fixed|"
    r"that\s+failed\s+earlier|initially|before\s+the\s+fix|on\s+the\s+first\s+run)\b",
    re.IGNORECASE,
)

_NEXT_RESOLVED_OR_NONTEST_RE = re.compile(
    r"\b(?:fixed|now\s+pass(?:es|ing)?|earlier|previously|no\s+longer|resolved|"
    r"added\s+retries|handlers?|requests?|parsing|places?|bug|typo|changed\s+nothing)\b",
    re.IGNORECASE,
)

_NEXT_TEST_FAILURE_RE = re.compile(
    r"(?:"
    r"\b(?:\d+|one|two|three|four|five)\s+(?:tests?|cases?|specs?|checks?|remaining\s+failures?)\b"
    r"[^.\n]{0,28}\bfail(?:ed|s|ing|ures?)?\b(?!\s+to\b)|"
    r"\bthe\s+(?:\d+\s+)?remaining\s+failures?\b"
    r")",
    re.IGNORECASE,
)

_NEIGHBOR_FAILURE_RE = re.compile(
    r"\b(?:\d+\s+(?:tests?\s+)?fail(?:ed|s|ing)?|fail(?:ed|s|ing)\b|failures?\b|errors?\b)\b",
    re.IGNORECASE,
)

_COMPETING_CATEGORY_NOUNS: dict[str, re.Pattern[str]] = {
    "test_run": re.compile(
        r"\b(?:deploy(?:ment)?|build|typecheck|lint(?:er)?|ruff|eslint|prettier|push|pr|pull\s+request|migration|email|message|smoke)\b",
        re.IGNORECASE,
    ),
    "build": re.compile(
        r"\b(?:tests?|pytest|jest|vitest|lint(?:er)?|ruff|eslint|prettier|typecheck|push|deploy(?:ment)?|migration)\b",
        re.IGNORECASE,
    ),
    "lint": re.compile(
        r"\b(?:tests?|pytest|jest|vitest|build|typecheck|push|deploy(?:ment)?|migration|prettier|format)\b",
        re.IGNORECASE,
    ),
}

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
    {
        "--help",
        "--version",
        "-V",
        "--collect-only",
        "--co",
        "--no-run",
        "--listTests",
        "--listtests",
        "--list",
    }
)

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
_PNPM_VALUE_FLAGS: frozenset[str] = _PKG_MGR_VALUE_FLAGS - {"-w"}
_GH_VALUE_FLAGS: frozenset[str] = frozenset({"-R", "--repo", "--hostname"})
_DOCKER_EXEC_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-e",
        "--env",
        "--env-file",
        "-u",
        "--user",
        "-w",
        "--workdir",
        "--index",
        "-v",
        "--volume",
        "-p",
        "--publish",
        "--name",
        "--network",
        "--entrypoint",
        "--platform",
    }
)
_PYTHON_VALUE_FLAGS: frozenset[str] = frozenset({"-W", "-X", "-Q"})
_VERCEL_VALUE_FLAGS: frozenset[str] = frozenset(
    {"--token", "-t", "--cwd", "--scope", "-S", "--local-config", "-A", "--global-config", "-Q"}
)
_HELM_VALUE_FLAGS: frozenset[str] = frozenset(
    {"-n", "--namespace", "--kubeconfig", "--kube-context", "--registry-config"}
)
_KUBECTL_VALUE_FLAGS: frozenset[str] = frozenset(
    {"-n", "--namespace", "--context", "--kubeconfig", "--cluster"}
)
_WRANGLER_VALUE_FLAGS: frozenset[str] = frozenset({"-c", "--config", "-e", "--env"})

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
        "vue-tsc",
        "svelte-check",
        "mypy",
        "pyright",
        "basedpyright",
        "ty",
        "webpack",
        "esbuild",
        "rollup",
        "tsup",
        "vite",
        "astro",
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
        "netlify-cli",
        "wrangler",
        "firebase",
        "cdk",
        "sls",
        "serverless",
        "sam",
        "modal",
        "convex",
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

_MAIL_EXECUTABLES: frozenset[str] = frozenset({"sendmail", "mail", "mailx", "mutt", "imsg"})

_READ_ONLY_CLI_EQUIVALENTS: frozenset[str] = frozenset(
    {"rg", "grep", "egrep", "fgrep", "ag", "ack", "find", "fd", "ls", "cat", "head", "tail"}
)

_INTERPRETER_PROGS: frozenset[str] = frozenset(
    {"python", "python3", "py", "node", "nodejs", "ruby", "perl", "bash", "sh", "zsh"}
)

_SCRIPT_TEST_RE = re.compile(r"(?:^|[_-])tests?(?:[_.-]|$)", re.IGNORECASE)
_SCRIPT_BUILD_RE = re.compile(r"(?:^|[_-])build(?:[_.-]|$)", re.IGNORECASE)
_SCRIPT_DEPLOY_RE = re.compile(r"(?:^|[_-])(?:deploy|release)(?:[_.-]|$)", re.IGNORECASE)
_SCRIPT_MIGRATE_RE = re.compile(r"(?:^|[_-])migrat(?:e|ion|ions)(?:[_.-]|$)", re.IGNORECASE)
_SCRIPT_MSG_RE = re.compile(
    r"(?:^|[_-])(?:send|mail|email|notify|slack|webhook|sms)(?:[_.-]|$)", re.IGNORECASE
)


@dataclass(frozen=True)
class ParsedShellSegment:
    """Normalized, unwrapped single command segment parsed from a shell command."""

    raw_segment: str
    tokens: tuple[str, ...]
    prog: str
    args: tuple[str, ...]
    categories: frozenset[str]
    core_sig: tuple[str, str | None] | None
    is_dry_run: bool = False
    is_noop: bool = False
    active_subdir: str | None = None
    is_last_in_pipe: bool = True
    from_child_shell: bool = False
    cwd_unknown: bool = False
    has_outer_redirect: bool = False
    is_negated: bool = False
    from_substitution: bool = False
    from_remote_shell: bool = False
    from_background: bool = False
    inner_exit_masked: bool = False
    from_subshell: bool = False
    cwd_in_compound: bool = False


@dataclass(frozen=True)
class ParsedShellClause:
    """Single top-level `;`-delimited shell clause containing one or more chained segments."""

    segments: tuple[ParsedShellSegment, ...]
    has_and_chain: bool
    has_or_chain: bool
    has_pipe: bool
    is_last_clause: bool
    has_git_stash_mutation: bool = False
    has_outer_redirect: bool = False
    raw_clause: str = ""
    is_background: bool = False


def _strip_shell_comments(command: str) -> str:
    """Strip unquoted shell `# ...` comments line-by-line, ignoring `${...#...}` and `$'...'`."""
    out_lines: list[str] = []
    for line in command.splitlines():
        in_sq = False
        ansi_c_sq = False
        in_dq = False
        in_bt = False
        escaped = False
        paren_depth = 0
        param_brace_depth = 0
        sub_stack: list[tuple[bool, int, int]] = []
        cut: int | None = None
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if escaped:
                escaped = False
                i += 1
                continue
            if ch == "\\" and (not in_sq or ansi_c_sq):
                escaped = True
                i += 1
                continue
            if not in_sq and not in_bt and ch == "$" and i + 1 < n and line[i + 1] == "$":
                i += 2
                continue
            if (
                not in_sq
                and not in_dq
                and not in_bt
                and ch == "$"
                and i + 1 < n
                and line[i + 1] == "'"
            ):
                in_sq = True
                ansi_c_sq = True
                i += 2
                continue
            if (
                not in_sq
                and not in_dq
                and not in_bt
                and ch == "$"
                and i + 1 < n
                and line[i + 1] == "{"
            ):
                param_brace_depth += 1
                i += 2
                continue
            if not in_sq and not in_bt and ch == "$" and i + 1 < n and line[i + 1] == "(":
                sub_stack.append((in_dq, paren_depth, param_brace_depth))
                in_dq = False
                paren_depth = 1
                param_brace_depth = 0
                i += 2
                continue
            if ch == "`" and not in_sq:
                in_bt = not in_bt
                i += 1
                continue
            if not in_bt:
                if ch == "'" and not in_dq:
                    in_sq = not in_sq
                    if not in_sq:
                        ansi_c_sq = False
                    i += 1
                    continue
                if ch == '"' and not in_sq:
                    in_dq = not in_dq
                    i += 1
                    continue
            if not in_sq and not in_dq and not in_bt:
                if param_brace_depth > 0:
                    if ch == "}":
                        param_brace_depth -= 1
                    i += 1
                    continue
                if ch == "(":
                    paren_depth += 1
                elif ch == ")":
                    if sub_stack and paren_depth == 1:
                        in_dq, paren_depth, param_brace_depth = sub_stack.pop()
                    elif paren_depth > 0:
                        paren_depth -= 1
                elif ch == "#" and (i == 0 or line[i - 1] in " \t;&|("):
                    cut = i
                    break
            i += 1
        out_lines.append(line if cut is None else line[:cut])
    return "\n".join(out_lines)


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
    """Strip env vars, shell keywords, and transparent wrappers (uv run, npx, sidefx, docker...)."""
    toks = list(tokens)
    for _ in range(14):
        while toks and (
            toks[0] in _SHELL_CONTROL_KEYWORDS
            or _ENV_ASSIGN_RE.match(toks[0])
            or toks[0] in ("(", ")")
        ):
            toks.pop(0)
        if toks and toks[0].startswith(("(", "{")) and len(toks[0]) > 1:
            toks[0] = toks[0].lstrip("({")
            continue
        if toks and toks[0] == "for" and "do" in toks:
            toks = toks[toks.index("do") + 1 :]
            continue
        if not toks:
            break

        raw_base = posixpath.basename(toks[0])
        base = (
            raw_base.split("@", 1)[0]
            if "@" in raw_base and not raw_base.startswith("@")
            else raw_base
        )

        # Backtick command substitution launcher: `` `which pytest` -q ``
        if toks[0].startswith("`"):
            end_bt: int | None = None
            for bt_i, bt_tok in enumerate(toks):
                if bt_i == 0 and bt_tok.endswith("`") and len(bt_tok) > 1:
                    end_bt = 0
                    break
                if bt_i > 0 and bt_tok.endswith("`"):
                    end_bt = bt_i
                    break
            if end_bt is not None:
                inner = " ".join(toks[: end_bt + 1]).strip("`").split()
                if len(inner) >= 2 and inner[0] in ("which", "command"):
                    toks = [inner[-1]] + toks[end_bt + 1 :]
                    continue

        if base in ("uvx", "pipx") and len(toks) >= 2:
            start = 2 if (base == "pipx" and toks[1] == "run") else 1
            idx = _skip_wrapper_flags(toks, start, _UVX_VALUE_FLAGS)
            if idx < len(toks):
                toks = toks[idx:]
                continue
            break

        if base == "sidefx" and len(toks) >= 2 and toks[1] == "wrap":
            if "--" in toks:
                toks = toks[toks.index("--") + 1 :]
                continue
            break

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
                toks = [toks[0]] + toks[sub_idx:]
                break

        if base in ("npx", "bunx", "pnpx"):
            idx = _skip_wrapper_flags(toks, 1, frozenset({"-p", "--package", "--prefix"}))
            if idx < len(toks):
                toks = toks[idx:]
                continue
            break

        if (
            base in ("poetry", "pipenv", "pdm", "hatch", "rye", "coverage", "doppler", "op")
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

        if base in ("mise", "direnv") and len(toks) >= 2 and toks[1] == "exec":
            idx = _skip_wrapper_flags(toks, 2, frozenset())
            if base == "direnv" and idx < len(toks):
                idx += 1  # skip dir argument in `direnv exec . pytest`
            if idx < len(toks):
                toks = toks[idx:]
                continue
            break

        if base in ("dotenv", "xargs"):
            idx = _skip_wrapper_flags(toks, 1, frozenset({"-e", "-f", "-I", "-n", "-P", "-L"}))
            if idx < len(toks):
                toks = toks[idx:]
                continue
            break

        if base == "bundle" and len(toks) >= 2 and toks[1] == "exec":
            toks = toks[2:]
            continue

        if base in ("pnpm", "yarn", "npm", "bun"):
            pm_flags = _PNPM_VALUE_FLAGS if base == "pnpm" else _PKG_MGR_VALUE_FLAGS
            sub_idx = _skip_wrapper_flags(toks, 1, pm_flags, stop_at_double_dash=False)
            if sub_idx < len(toks) and toks[sub_idx] == "exec":
                cmd_idx = _skip_wrapper_flags(toks, sub_idx + 1, pm_flags)
                if cmd_idx < len(toks):
                    toks = toks[cmd_idx:]
                    continue

        if base in (
            "sudo",
            "env",
            "nohup",
            "time",
            "command",
            "xvfb-run",
            "caffeinate",
            "stdbuf",
            "arch",
        ):
            idx = 1
            while idx < len(toks) and (
                toks[idx].startswith("-") or _ENV_ASSIGN_RE.match(toks[idx])
            ):
                if base in ("sudo", "stdbuf") and toks[idx] in (
                    "-u",
                    "-g",
                    "-p",
                    "-C",
                    "-o",
                    "-e",
                    "-i",
                ):
                    idx += 2
                else:
                    idx += 1
            if idx < len(toks):
                toks = toks[idx:]
                continue
            break

        if base == "script" and len(toks) >= 3:
            idx = _skip_wrapper_flags(toks, 1, frozenset())
            if idx + 1 < len(toks):
                toks = toks[idx + 1 :]  # skip typescript file path (`/dev/null`)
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
                idx += 1
            if idx < len(toks):
                toks = toks[idx:]
                continue
            break

        # `docker exec/run` and `docker compose exec/run`
        if base == "docker" and len(toks) >= 3:
            if toks[1] in ("exec", "run"):
                idx = _skip_wrapper_flags(toks, 2, _DOCKER_EXEC_VALUE_FLAGS)
                if idx + 1 < len(toks):
                    toks = toks[idx + 1 :]  # skip container/image name
                    continue
            elif toks[1] == "compose" and len(toks) >= 5 and toks[2] in ("exec", "run"):
                idx = _skip_wrapper_flags(toks, 3, _DOCKER_EXEC_VALUE_FLAGS)
                if idx + 1 < len(toks):
                    toks = toks[idx + 1 :]  # skip service name
                    continue

        break

    while toks and toks[-1] in (")", "}", ";"):
        toks.pop()
    if toks and len(toks[-1]) > 1 and toks[-1].endswith((")", "}")):
        last = toks[-1]
        extra_paren = last.count(")") - last.count("(")
        extra_brace = last.count("}") - last.count("{")
        end_idx = len(last)
        while end_idx > 1:
            ch = last[end_idx - 1]
            if ch == ")" and extra_paren > 0:
                end_idx -= 1
                extra_paren -= 1
            elif ch == "}" and extra_brace > 0:
                end_idx -= 1
                extra_brace -= 1
            else:
                break
        if end_idx < len(last):
            toks[-1] = last[:end_idx]
    return toks


_LEADING_GROUP_PREFIX_RE = re.compile(
    r"^(?:(?:if|elif|while|until|do|then|else|!|command|builtin|nohup|"
    r"(?:time|nice)(?:\s+-[a-zA-Z]+)*)\s+)+"
)


def _is_single_command_tail(tail: str) -> bool:
    """Return True if `tail` has no top-level `;`, newline, background `&`, `&&`, `||`, or `|`."""
    parts = _split_top_level_semicolons_with_bg(tail)
    return (
        len(parts) == 1
        and not parts[0][1]
        and len(_split_top_level_delims(tail, ("&&", "||", "|"))) == 1
    )


def _extract_subshell_and_substitution_bodies(text: str) -> list[str]:
    """Extract inner commands from `( ... ) [redirects]`, `$( ... )`, `<(...)`, and `{ ...; }`."""
    bodies: list[str] = []
    s = _LEADING_GROUP_PREFIX_RE.sub("", text.strip())
    if s.startswith(("(", "{")):
        open_ch = s[0]
        close_ch = ")" if open_ch == "(" else "}"
        depth = 0
        param_brace_depth = 0
        in_sq = False
        in_dq = False
        escaped = False
        i_s = 0
        n_s = len(s)
        while i_s < n_s:
            ch = s[i_s]
            if escaped:
                escaped = False
                i_s += 1
                continue
            if ch == "\\" and not in_sq:
                escaped = True
                i_s += 1
                continue
            if ch == "'" and not in_dq:
                in_sq = not in_sq
            elif ch == '"' and not in_sq:
                in_dq = not in_dq
            elif not in_sq and not in_dq:
                if ch == "$" and i_s + 1 < n_s and s[i_s + 1] == "{":
                    param_brace_depth += 1
                    i_s += 2
                    continue
                if param_brace_depth > 0:
                    if ch == "}":
                        param_brace_depth -= 1
                    i_s += 1
                    continue
                if ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                    if depth == 0:
                        tail = s[i_s + 1 :].strip()
                        # Unwrap `(a; b)` [redirects] ONLY when tail is purely redirects
                        if not tail or (
                            re.match(r"(?:\d*[<>]|&>)", tail) and _is_single_command_tail(tail)
                        ):
                            inner = s[1:i_s].strip()
                            if inner:
                                bodies.append(inner)
                                return bodies
                        break
            i_s += 1

    # Scan `$(...)` and backticks `` `...` `` with a linear pointer (O(N))
    in_sq = False
    in_dq = False
    escaped = False
    stack: list[int] = []
    bt_start: int | None = None
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_dq and bt_start is None:
            in_sq = not in_sq
            i += 1
            continue
        if ch == '"' and not in_sq and bt_start is None:
            in_dq = not in_dq
            i += 1
            continue
        if not in_sq:
            if ch == "`" and not stack:
                if bt_start is None:
                    bt_start = i + 1
                else:
                    inner = s[bt_start:i].strip()
                    if inner:
                        bodies.append(inner)
                    bt_start = None
                i += 1
                continue
            if bt_start is None:
                if (
                    (ch == "$" or (not in_dq and ch in ("<", ">")))
                    and i + 1 < n
                    and s[i + 1] == "("
                ):
                    stack.append(i + 2)
                    i += 2
                    continue
                if ch == "(" and stack:
                    stack.append(-1)
                elif ch == ")" and stack:
                    start_idx = stack.pop()
                    if start_idx >= 0 and not stack:
                        inner = s[start_idx:i].strip()
                        if inner:
                            bodies.append(inner)
        i += 1
    return bodies


def _git_subcommand(tokens: list[str]) -> str | None:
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
    idx = _skip_wrapper_flags(tokens, 1, _GH_VALUE_FLAGS, stop_at_double_dash=False)
    return [t.lower() for t in tokens[idx:]]


def _classify_unwrapped_tokens(
    tokens: list[str], *, raw_segment: str = "", raw_command: str = ""
) -> tuple[frozenset[str], bool, bool]:
    """Return `(categories, is_dry_run, is_noop)` for unwrapped original-case tokens."""
    if not tokens:
        return frozenset(), False, False

    raw_base = posixpath.basename(tokens[0])
    prog = (
        raw_base.split("@", 1)[0] if "@" in raw_base and not raw_base.startswith("@") else raw_base
    ).lower()
    args = tokens[1:]
    low_args = [t.lower() for t in args]

    if any(a in _NOOP_INFO_FLAGS for a in args) or args == ["-h"]:
        return frozenset(), False, True

    # Reject `--dry-run` AND `--dry-run=client` / `--dry-run=server` (Minor finding!)
    is_dry_run = any(a == "--dry-run" or a.startswith("--dry-run=") for a in low_args)
    if is_dry_run:
        return frozenset(), True, False

    cats: set[str] = set()

    # Python (skip interpreter flags like `-B`, `-W error`, `-X dev` before `-m` or script!)
    if prog in ("python", "python3", "py") or re.fullmatch(r"python3\.\d+", prog):
        p_idx = 0
        while (
            p_idx < len(args)
            and args[p_idx].startswith("-")
            and args[p_idx] not in ("-m", "-c", "-")
        ):
            if args[p_idx] in _PYTHON_VALUE_FLAGS and p_idx + 1 < len(args):
                p_idx += 2
            else:
                p_idx += 1
        rem_low = low_args[p_idx:]
        if len(rem_low) >= 2 and rem_low[0] == "-m":
            mod = rem_low[1]
            if mod in ("pytest", "unittest", "doctest"):
                cats.add("test_run")
            elif mod in ("build", "hatch", "mypy", "pyright", "compileall"):
                cats.add("build")
            elif mod in ("ruff", "flake8", "black", "isort", "pylint"):
                cats.add("lint")
            elif mod in ("alembic", "yoyo") and any(
                a in ("upgrade", "downgrade", "stamp", "apply") for a in rem_low[2:]
            ):
                cats.add("migration")
            elif mod == "twine" and "upload" in rem_low[2:]:
                cats.add("deploy")
            elif mod == "handoff_verify" and "eval" in rem_low:
                cats.add("test_run")
        elif rem_low and rem_low[0] == "-c":
            code_str = " ".join(args[p_idx + 1 :])
            if any(k in code_str for k in ("sendmail", "requests.post", "httpx.post", "webhook")):
                cats.add("message_send")
                cats.add("external_tool")
        elif rem_low and rem_low[0] == "-":
            # `python3 - <<'EOF' ... smtplib ... sendmail` (checked via full raw_command)
            heredoc_hay = raw_command or raw_segment
            if any(
                k in heredoc_hay for k in ("sendmail", "smtplib", "requests.post", "httpx.post")
            ):
                cats.add("message_send")
        elif rem_low:
            script_arg = rem_low[0]
            script_base = posixpath.basename(script_arg)
            if script_base == "manage.py":
                if "migrate" in rem_low:
                    cats.add("migration")
                elif "test" in rem_low:
                    cats.add("test_run")
            elif script_base == "setup.py" and any(
                a in ("sdist", "bdist_wheel", "build") for a in rem_low[1:]
            ):
                cats.add("build")
            elif script_base.endswith(".py"):
                if _SCRIPT_TEST_RE.search(script_base):
                    cats.add("test_run")
                if _SCRIPT_DEPLOY_RE.search(script_base):
                    cats.add("deploy")
                if _SCRIPT_MIGRATE_RE.search(script_base):
                    cats.add("migration")
                if _SCRIPT_BUILD_RE.search(script_base):
                    cats.add("build")
                if _SCRIPT_MSG_RE.search(script_base):
                    cats.add("message_send")

    if prog in ("bash", "sh", "zsh") and low_args and not low_args[0].startswith("-"):
        script_base = posixpath.basename(low_args[0])
        if _SCRIPT_TEST_RE.search(script_base):
            cats.add("test_run")
        if _SCRIPT_BUILD_RE.search(script_base):
            cats.add("build")
        if "lint" in script_base:
            cats.add("lint")
        if _SCRIPT_DEPLOY_RE.search(script_base):
            cats.add("deploy")
        if _SCRIPT_MIGRATE_RE.search(script_base):
            cats.add("migration")
        if _SCRIPT_MSG_RE.search(script_base):
            cats.add("message_send")

    if prog in ("node", "nodejs"):
        if "--test" in low_args or (
            len(low_args) >= 2 and low_args[0] == "--run" and "test" in low_args[1]
        ):
            cats.add("test_run")
        for a in low_args:
            b = posixpath.basename(a)
            if not b.endswith((".js", ".mjs", ".cjs", ".ts")):
                continue
            if _SCRIPT_TEST_RE.search(b):
                cats.add("test_run")
            if _SCRIPT_BUILD_RE.search(b):
                cats.add("build")
            if _SCRIPT_DEPLOY_RE.search(b):
                cats.add("deploy")
            if _SCRIPT_MIGRATE_RE.search(b):
                cats.add("migration")
            if _SCRIPT_MSG_RE.search(b):
                cats.add("message_send")

    if prog == "deno":
        sub = low_args[0] if low_args else ""
        if sub == "test":
            cats.add("test_run")
        elif sub in ("check", "compile", "bundle"):
            cats.add("build")
        elif sub in ("lint", "fmt"):
            cats.add("lint")

    if prog == "php" and low_args and posixpath.basename(low_args[0]) == "artisan":
        if "test" in low_args:
            cats.add("test_run")
        if any("migrat" in a for a in low_args):
            cats.add("migration")

    if prog == "flutter":
        sub = low_args[0] if low_args else ""
        if sub == "test":
            cats.add("test_run")
        elif sub == "build":
            cats.add("build")

    if prog == "xcodebuild":
        if "test" in low_args:
            cats.add("test_run")
        if "build" in low_args or not low_args:
            cats.add("build")

    if prog in _TEST_EXECUTABLES:
        cats.add("test_run")
    if prog in _LINT_EXECUTABLES:
        cats.add("lint")
    if prog in _BUILD_EXECUTABLES and prog != "xcodebuild":
        cats.add("build")
    if prog in _MAIL_EXECUTABLES:
        cats.add("message_send")

    # Messaging CLIs (`gws gmail +send`, `himalaya`, `discord-cli`, `osascript ... Mail`)
    if prog in ("gws", "himalaya", "discord-cli") and any(
        a in ("send", "+send", "post") for a in low_args
    ):
        cats.add("message_send")
    if prog == "osascript" and "send" in " ".join(low_args):
        cats.add("message_send")

    # Deploy CLIs with flag-aware subcommand checks (I2 + I4)
    if prog in _DEPLOY_EXECUTABLES:
        if prog == "vercel":
            v_idx = _skip_wrapper_flags(tokens, 1, _VERCEL_VALUE_FLAGS, stop_at_double_dash=False)
            v_pos = tokens[v_idx].lower() if v_idx < len(tokens) else ""
            # `vercel`, `vercel --prod`, `vercel --token x --prod`, `vercel ./dist --prod`
            if v_pos not in (
                "ls",
                "list",
                "inspect",
                "logs",
                "whoami",
                "projects",
                "env",
                "pull",
                "login",
                "link",
            ):
                cats.add("deploy")
        elif prog == "helm":
            h_idx = _skip_wrapper_flags(tokens, 1, _HELM_VALUE_FLAGS, stop_at_double_dash=False)
            h_pos = tokens[h_idx].lower() if h_idx < len(tokens) else ""
            if h_pos in ("upgrade", "install"):
                cats.add("deploy")
        elif prog == "wrangler":
            w_idx = _skip_wrapper_flags(tokens, 1, _WRANGLER_VALUE_FLAGS, stop_at_double_dash=False)
            w_rem = [t.lower() for t in tokens[w_idx:]]
            w_pos = w_rem[0] if w_rem else ""
            if w_pos in ("deploy", "publish") or (w_pos == "pages" and "deploy" in w_rem):
                cats.add("deploy")
            elif w_pos == "d1" and "migrations" in w_rem and "apply" in w_rem:
                cats.add("migration")
        elif prog == "twine":
            if "upload" in low_args:
                cats.add("deploy")
        elif prog == "terraform":
            t_pos = next((a for a in low_args if not a.startswith("-")), "")
            if t_pos in ("apply", "destroy"):
                cats.add("deploy")
        elif prog == "pulumi":
            p_pos = next((a for a in low_args if not a.startswith("-")), "")
            if p_pos in ("up", "destroy"):
                cats.add("deploy")
        elif prog in (
            "netlify",
            "netlify-cli",
            "firebase",
            "cdk",
            "sls",
            "serverless",
            "sam",
            "modal",
            "convex",
        ):
            d_pos = next((a for a in low_args if not a.startswith("-")), "")
            if d_pos in ("deploy", "publish", "redeploy"):
                cats.add("deploy")
        elif prog == "railway":
            r_pos = next((a for a in low_args if not a.startswith("-")), "")
            if r_pos in ("up", "deploy", "redeploy"):
                cats.add("deploy")
        elif prog == "kamal":
            k_pos = next((a for a in low_args if not a.startswith("-")), "")
            if k_pos in ("deploy", "redeploy", "setup"):
                cats.add("deploy")
        elif prog == "heroku":
            hk_pos = next((a for a in low_args if not a.startswith("-")), "")
            if hk_pos in ("container:release", "releases:rollback"):
                cats.add("deploy")
        else:
            cats.add("deploy")

    if prog == "handoff-verify" and low_args and low_args[0] == "eval":
        cats.add("test_run")

    # Package managers (`npm`, `pnpm`, `yarn`, `bun`) with flag skipping after `run` too (I4)
    if prog in ("npm", "pnpm", "yarn", "bun"):
        pm_flags = _PNPM_VALUE_FLAGS if prog == "pnpm" else _PKG_MGR_VALUE_FLAGS
        sub_idx = _skip_wrapper_flags(tokens, 1, pm_flags, stop_at_double_dash=False)
        rem = [t.lower() for t in tokens[sub_idx:]]
        if rem and rem[0] == "workspace" and len(rem) >= 3:
            rem = rem[2:]
        sub = rem[0] if rem else ""
        if sub == "run":
            s_idx = _skip_wrapper_flags(tokens, sub_idx + 1, pm_flags, stop_at_double_dash=False)
            script = tokens[s_idx].lower() if s_idx < len(tokens) else ""
        else:
            script = sub
        if script in ("test", "t", "vitest", "jest", "e2e", "unit", "verify", "ci") or (
            script.startswith("test:") or script.endswith(":test")
        ):
            cats.add("test_run")
        if script in (
            "build",
            "typecheck",
            "type-check",
            "check-types",
            "tsc",
            "compile",
            "check",
        ) or (script.startswith(("build:", "typecheck:"))):
            cats.add("build")
        if script in ("lint", "format", "fmt", "prettier", "check") or (
            script.startswith(("lint:", "format:", "fmt:"))
        ):
            cats.add("lint")
        if script in ("deploy", "release", "publish") or script.startswith("deploy:"):
            cats.add("deploy")
        if "migrate" in script or script in ("db:migrate", "db:push"):
            cats.add("migration")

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

    if prog == "next" and low_args:
        if low_args[0] == "build":
            cats.add("build")
        elif low_args[0] == "lint":
            cats.add("lint")

    if prog in ("uv", "hatch", "poetry", "flit"):
        first_pos = next((a for a in low_args if not a.startswith("-")), "")
        if first_pos == "build":
            cats.add("build")
        elif first_pos == "publish":
            cats.add("deploy")

    if prog == "cargo":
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
            if "test" in t or t in ("check", "ci", "verify"):
                cats.add("test_run")
            if "build" in t or t in ("all", "compile", "typecheck"):
                cats.add("build")
            if "lint" in t or "fmt" in t or "format" in t or t == "check":
                cats.add("lint")
            if "deploy" in t or "release" in t or "publish" in t:
                cats.add("deploy")
            if "migrat" in t:
                cats.add("migration")

    if prog in ("mvn", "mvnw", "gradle", "gradlew", "dotnet", "swift", "mix", "zig"):
        if any(a == "test" or ":test" in a or a.startswith("test") for a in low_args):
            cats.add("test_run")
        if any(
            a in ("build", "compile", "package", "assemble")
            or a.startswith("assemble")
            or ":build" in a
            or ":assemble" in a
            for a in low_args
        ):
            cats.add("build")
        if "ecto.migrate" in low_args or (
            prog == "dotnet"
            and "ef" in low_args
            and "database" in low_args
            and "update" in low_args
        ):
            cats.add("migration")

    if prog == "git":
        sub = _git_subcommand(tokens)
        if sub == "commit":
            cats.add("git_commit")
        elif sub == "push":
            if "-n" in args:
                return frozenset(), True, False
            cats.add("git_push")
            if "heroku" in low_args:
                cats.add("deploy")
        elif sub == "rm":
            cats.add("file_delete")
            cats.add("file_write")
        elif sub in ("mv", "apply"):
            cats.add("file_write")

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
            elif pair == ("workflow", "run"):
                cats.add("external_tool")
                if any("deploy" in a or "release" in a for a in gh_args[2:]):
                    cats.add("deploy")
            elif pair in (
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

    if prog == "docker":
        if "build" in low_args:
            cats.add("build")
        if "push" in low_args or ("compose" in low_args and "up" in low_args):
            cats.add("deploy")
    if prog == "rsync" and any(":" in a for a in args):
        cats.add("deploy")
    if prog in ("fly", "flyctl") and "deploy" in low_args:
        cats.add("deploy")
    if prog == "kubectl":
        k_idx = _skip_wrapper_flags(tokens, 1, _KUBECTL_VALUE_FLAGS, stop_at_double_dash=False)
        k_sub = tokens[k_idx].lower() if k_idx < len(tokens) else ""
        if k_sub in ("apply", "rollout", "set"):
            cats.add("deploy")
    if prog == "aws" and len(low_args) >= 2:
        svc, op = low_args[0], low_args[1]
        if svc in ("ses", "sesv2") and op.startswith("send") or svc == "sns" and op == "publish":
            cats.add("message_send")
        elif (
            (svc == "s3" and op in ("sync", "cp", "mv", "rm"))
            or (svc == "deploy" and "create-deployment" in low_args)
            or (
                svc in ("ecs", "lambda", "eks")
                and any(op.startswith(p) for p in ("update-", "deploy", "put-", "create-"))
            )
        ):
            cats.add("deploy")
    if prog == "gcloud" and "deploy" in low_args:
        cats.add("deploy")
    if prog == "supabase" and "functions" in low_args and "deploy" in low_args:
        cats.add("deploy")

    # Migration CLIs
    if (
        (prog == "alembic" and any(a in ("upgrade", "downgrade", "stamp") for a in low_args))
        or (
            prog in ("flyway", "liquibase", "goose", "golang-migrate")
            and any(a in ("migrate", "update", "up", "down", "redo") for a in low_args)
        )
        or (prog == "migrate" and any(a in ("up", "down") for a in low_args))
        or (
            prog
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
        )
        or (prog in ("rails", "rake", "django-admin") and any("migrat" in a for a in low_args))
        or (
            prog == "flask"
            and "db" in low_args
            and any(a in ("upgrade", "downgrade") for a in low_args)
        )
        or (
            prog in ("psql", "sqlite3", "mysql")
            and any("migrat" in a for a in low_args + [raw_segment.lower()])
        )
    ):
        cats.add("migration")
    if prog == "rails" and "test" in low_args:
        cats.add("test_run")

    # HTTP / webhook / messaging CLIs (preserve case! `-F` != `-f`, handle `-d@file`, `-sSd`)
    if prog == "curl":
        explicit_method: str | None = None
        has_body_flag = False
        body_payload = ""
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
            ):
                has_body_flag = True
                if idx + 1 < len(args):
                    body_payload += " " + args[idx + 1]
            elif a.startswith(("-d", "-F", "--data=", "--data-raw=", "--form=", "--json=")):
                has_body_flag = True
                body_payload += " " + a
            elif a.startswith("-") and not a.startswith("--") and ("d" in a[1:] or "F" in a[1:]):
                # Combined short flags like `-sSd '{"text":1}'`
                has_body_flag = True
                if idx + 1 < len(args):
                    body_payload += " " + args[idx + 1]
            idx += 1

        is_mutating_curl = explicit_method in ("POST", "PUT", "PATCH", "DELETE") or (
            explicit_method is None and has_body_flag
        )
        # Reject GraphQL read queries (`{"query":"{me}"}` to `/graphql`)
        joined_low = " ".join(low_args)
        is_graphql_query = (
            "/graphql" in joined_low
            and '"query"' in body_payload
            and "mutation" not in body_payload.lower()
        )
        if is_mutating_curl and not is_graphql_query:
            if "/merge" in joined_low:
                cats.add("pr_merge")
            else:
                cats.add("message_send")
                cats.add("external_tool")
    elif (
        prog in ("http", "xh")
        and any(a.upper() in ("POST", "PUT", "PATCH", "DELETE") for a in args)
        or prog == "wget"
        and any(a.startswith(("--post-data", "--post-file", "--method=POST")) for a in args)
    ):
        cats.add("message_send")
        cats.add("external_tool")

    # Custom script paths (`./scripts/deploy.sh`, `./run_tests.sh`, `./migrate.sh`)
    if prog.endswith((".sh", ".bash", ".zsh", ".py", ".js", ".ts", ".mjs")) or "/" in tokens[0]:
        if _SCRIPT_TEST_RE.search(prog):
            cats.add("test_run")
        if _SCRIPT_BUILD_RE.search(prog):
            cats.add("build")
        if "lint" in prog:
            cats.add("lint")
        if _SCRIPT_DEPLOY_RE.search(prog):
            cats.add("deploy")
        if _SCRIPT_MIGRATE_RE.search(prog):
            cats.add("migration")
        if _SCRIPT_MSG_RE.search(prog):
            cats.add("message_send")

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
    if prog in ("npm", "pnpm", "yarn", "bun"):
        pm_flags = _PNPM_VALUE_FLAGS if prog == "pnpm" else _PKG_MGR_VALUE_FLAGS
        sub_idx = _skip_wrapper_flags(tokens, 1, pm_flags, stop_at_double_dash=False)
        if sub_idx < len(tokens):
            sub = tokens[sub_idx].lower()
            if sub == "run":
                s_idx = _skip_wrapper_flags(
                    tokens, sub_idx + 1, pm_flags, stop_at_double_dash=False
                )
                return (prog, tokens[s_idx].lower() if s_idx < len(tokens) else "run")
            return (prog, sub)
        return (prog, None)
    sub: str | None = None
    idx = 1
    while idx < len(tokens):
        t = tokens[idx]
        if t == "-m" and prog in ("python", "python3", "py") and idx + 1 < len(tokens):
            return (prog, tokens[idx + 1].lower())
        if t.startswith("-"):
            if prog in ("python", "python3", "py") and t in _PYTHON_VALUE_FLAGS:
                idx += 2
            else:
                idx += 1
            continue
        sub = posixpath.basename(t).lower() if prog in _INTERPRETER_PROGS else t.lower()
        break
    return (prog, sub)


def _split_top_level_semicolons_with_bg(command: str) -> list[tuple[str, bool]]:
    """Split on top-level `;`, `\n`, and single `&` outside quotes and `(...)` subshells.

    Returns `(clause_text, is_background)` tuples so backgrounded `&` clauses can be distinguished.
    """
    parts: list[tuple[str, bool]] = []
    buf: list[str] = []
    in_sq = False
    ansi_c_sq = False
    in_dq = False
    in_bt = False
    escaped = False
    paren_depth = 0
    param_brace_depth = 0
    sub_stack: list[tuple[bool, int, int]] = []
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and (not in_sq or ansi_c_sq):
            buf.append(ch)
            escaped = True
            i += 1
            continue
        # R14-NB4: `$$` is shell PID, never start of ANSI-C `$'...'`
        if not in_sq and not in_bt and ch == "$" and i + 1 < n and command[i + 1] == "$":
            buf.append("$$")
            i += 2
            continue
        if (
            not in_sq
            and not in_dq
            and not in_bt
            and ch == "$"
            and i + 1 < n
            and command[i + 1] == "'"
        ):
            in_sq = True
            ansi_c_sq = True
            buf.append("$'")
            i += 2
            continue
        if (
            not in_sq
            and not in_dq
            and not in_bt
            and ch == "$"
            and i + 1 < n
            and command[i + 1] == "{"
        ):
            param_brace_depth += 1
            buf.append("${")
            i += 2
            continue
        if not in_sq and not in_bt and ch == "$" and i + 1 < n and command[i + 1] == "(":
            sub_stack.append((in_dq, paren_depth, param_brace_depth))
            in_dq = False
            paren_depth = 1
            param_brace_depth = 0
            buf.append("$(")
            i += 2
            continue
        if ch == "`" and not in_sq:
            in_bt = not in_bt
            buf.append(ch)
            i += 1
            continue
        if not in_bt:
            if ch == "'" and not in_dq:
                in_sq = not in_sq
                if not in_sq:
                    ansi_c_sq = False
                buf.append(ch)
                i += 1
                continue
            if ch == '"' and not in_sq:
                in_dq = not in_dq
                buf.append(ch)
                i += 1
                continue
        if not in_sq and not in_dq and not in_bt:
            if param_brace_depth > 0:
                if ch == "}":
                    param_brace_depth -= 1
                buf.append(ch)
                i += 1
                continue
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                if sub_stack and paren_depth == 1:
                    in_dq, paren_depth, param_brace_depth = sub_stack.pop()
                elif paren_depth > 0:
                    paren_depth -= 1
            elif paren_depth == 0 and not sub_stack and ch in (";", "\n"):
                seg = "".join(buf).strip()
                if seg:
                    parts.append((seg, False))
                buf = []
                i += 1
                continue
            elif paren_depth == 0 and not sub_stack and ch == "&":
                prev_ch = command[i - 1] if i > 0 else ""
                next_ch = command[i + 1] if i + 1 < n else ""
                if prev_ch not in ("&", ">", "<") and next_ch not in ("&", ">"):
                    seg = "".join(buf).strip()
                    if seg:
                        parts.append((seg, True))
                    buf = []
                    i += 1
                    continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append((tail, False))
    return parts


def _split_top_level_semicolons(command: str) -> list[str]:
    """Split on top-level `;`, `\n`, and single `&` outside quotes and `(...)` subshells."""
    return [seg for seg, _ in _split_top_level_semicolons_with_bg(command)]


_SHELL_VAR_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STANDALONE_VAR_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(\+?=)(.*)$", re.DOTALL)
_FOR_LOOP_VAR_RE = re.compile(
    r"^(?:(?:do|then|else|elif|!)\s+)*(?:for|select)\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\b"
)
_INLINE_VAR_MUT_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_-])([A-Za-z_][A-Za-z0-9_]*)\+?=|"
    r"\$\{([A-Za-z_][A-Za-z0-9_]*):?=|"
    r"\b(?:for|select)\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\b)"
)
_MAX_SHELL_VARS = 64
_MAX_SHELL_VAR_LEN = 1024
_MAX_EXPANDED_SEG_LEN = 32_768
_START_PWD_SENTINEL = "\x00START_PWD"


def _strip_single_quoted_spans(text: str) -> str:
    """Replace `'...'` spans with spaces (outside double quotes) in O(N) for mutation scans."""
    if "'" not in text:
        return text
    out: list[str] = []
    in_sq = False
    in_dq = False
    escaped = False
    for ch in text:
        if escaped:
            out.append(ch)
            escaped = False
            continue
        if ch == "\\" and not in_sq:
            out.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            out.append(" ")
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            out.append(ch)
            continue
        out.append(" " if in_sq else ch)
    return "".join(out)


def _invalidate_inline_var_mutations(
    text: str,
    shell_vars: dict[str, str],
    *,
    poison_set: set[str] | None = None,
) -> None:
    """Invalidate vars assigned inside inline blocks (`f(){ F=...; }`, `case`, `${F:=...}`)."""
    if not shell_vars and poison_set is None:
        return
    scan = _strip_single_quoted_spans(text)
    for m in _INLINE_VAR_MUT_RE.finditer(scan):
        v = m.group(1) or m.group(2) or m.group(3)
        if v:
            shell_vars.pop(v, None)
            if poison_set is not None:
                poison_set.add(v)


def _has_unquoted_gt(text: str) -> bool:
    """Return True if `text` contains an unquoted `>` outside `'...'` and `\"...\"`."""
    if ">" not in text:
        return False
    in_sq = False
    in_dq = False
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and not in_sq:
            escaped = True
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            continue
        if not in_sq and not in_dq and ch == ">":
            return True
    return False


def _tag_segs(
    segs: list[ParsedShellSegment],
    *,
    has_outer_redirect: bool = False,
    from_substitution: bool = False,
    from_remote_shell: bool = False,
    from_background: bool = False,
    is_negated: bool = False,
    inner_exit_masked: bool = False,
    from_subshell: bool = False,
    cwd_in_compound: bool = False,
) -> list[ParsedShellSegment]:
    if not (
        has_outer_redirect
        or from_substitution
        or from_remote_shell
        or from_background
        or is_negated
        or inner_exit_masked
        or from_subshell
        or cwd_in_compound
    ):
        return segs
    return [
        ParsedShellSegment(
            raw_segment=s.raw_segment,
            tokens=s.tokens,
            prog=s.prog,
            args=s.args,
            categories=s.categories,
            core_sig=s.core_sig,
            is_dry_run=s.is_dry_run,
            is_noop=s.is_noop,
            active_subdir=s.active_subdir,
            is_last_in_pipe=s.is_last_in_pipe,
            from_child_shell=s.from_child_shell,
            cwd_unknown=s.cwd_unknown,
            has_outer_redirect=(s.has_outer_redirect or has_outer_redirect),
            is_negated=(s.is_negated or is_negated),
            from_substitution=(s.from_substitution or from_substitution),
            from_remote_shell=(s.from_remote_shell or from_remote_shell),
            from_background=(s.from_background or from_background),
            inner_exit_masked=(s.inner_exit_masked or inner_exit_masked),
            from_subshell=(s.from_subshell or from_subshell),
            cwd_in_compound=(s.cwd_in_compound or cwd_in_compound),
        )
        for s in segs
    ]


def _split_raw_shell_words(text: str) -> list[str]:
    """Split a shell clause into raw quote-preserving words in O(N) time."""
    words: list[str] = []
    buf: list[str] = []
    in_sq = False
    in_dq = False
    escaped = False
    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and not in_sq:
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            buf.append(ch)
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            buf.append(ch)
            continue
        if not in_sq and not in_dq and ch in " \t\r\n":
            if buf:
                words.append("".join(buf))
                buf = []
            continue
        buf.append(ch)
    if buf:
        words.append("".join(buf))
    return words


def _unquoted_brace_delta(clause_text: str) -> tuple[int, int]:
    """Count unquoted standalone `{` openings and `}` closings in a clause (O(N))."""
    opens = 0
    closes = 0
    in_sq = False
    in_dq = False
    escaped = False
    i = 0
    n = len(clause_text)
    while i < n:
        ch = clause_text[i]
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
        if not in_sq and not in_dq:
            prev_ch = clause_text[i - 1] if i > 0 else " "
            next_ch = clause_text[i + 1] if i + 1 < n else " "
            # Skip `${VAR}` and `{a,b}` brace expansion; count block delimiters only.
            if ch == "{" and prev_ch in " \t;()&|" and next_ch in " \t;\n":
                opens += 1
            elif ch == "}" and prev_ch in " \t;\n" and next_ch in " \t;&|)\n":
                closes += 1
        i += 1
    return opens, closes


def _expand_var_value(
    raw_val: str,
    shell_vars: dict[str, str],
    active_subdir: str | None,
    *,
    cwd_unknown: bool = False,
) -> tuple[str, bool]:
    """Resolve a static shell variable RHS respecting quotes; reject dynamic expansions."""
    out: list[str] = []
    out_len = 0
    in_sq = False
    in_dq = False
    i = 0
    n = len(raw_val)
    while i < n:
        ch = raw_val[i]
        if in_sq:
            if ch == "'":
                in_sq = False
            else:
                out.append(ch)
                out_len += 1
            i += 1
        elif ch == "\\" and i + 1 < n:
            nxt = raw_val[i + 1]
            if in_dq and nxt not in ('"', "\\", "$", "`"):
                out.append("\\")
                out_len += 1
            out.append(nxt)
            out_len += 1
            i += 2
        elif ch == "'" and not in_dq:
            in_sq = True
            i += 1
        elif ch == '"':
            in_dq = not in_dq
            i += 1
        elif ch == "`":
            return "", False
        elif ch == "$":
            if i + 1 < n and raw_val[i + 1] == "(":
                return "", False
            if i + 1 < n and raw_val[i + 1] == "{":
                end_b = raw_val.find("}", i + 2)
                if end_b == -1:
                    return "", False
                var_name = raw_val[i + 2 : end_b]
                if not _SHELL_VAR_NAME_RE.fullmatch(var_name):
                    return "", False
                i = end_b + 1
            else:
                m_v = _SHELL_VAR_NAME_RE.match(raw_val, i + 1)
                if not m_v:
                    return "", False
                var_name = m_v.group(0)
                i = m_v.end()
            if var_name == "PWD":
                if cwd_unknown:
                    return "", False
                if active_subdir and not active_subdir.startswith("$"):
                    repl = active_subdir
                elif active_subdir is None:
                    repl = _START_PWD_SENTINEL
                else:
                    return "", False
            elif var_name in shell_vars:
                repl = shell_vars[var_name]
            else:
                return "", False
            out_len += len(repl)
            if out_len > _MAX_SHELL_VAR_LEN:
                return "", False
            out.append(repl)
        else:
            out.append(ch)
            out_len += 1
            i += 1
        if out_len > _MAX_SHELL_VAR_LEN:
            return "", False
    if in_sq or in_dq:
        return "", False
    return "".join(out), True


def _invalidate_vars_from_mutating_builtin(
    words: list[str],
    shell_vars: dict[str, str],
) -> None:
    """Invalidate `shell_vars` entries mutated by `read`, `printf -v`, `source`, `.`, `eval`."""
    if not words or not shell_vars:
        return
    wi = 0
    while wi < len(words) and (
        words[wi] in ("then", "else", "elif", "do", "while", "until", "if", "!")
        or _STANDALONE_VAR_ASSIGN_RE.match(words[wi])
    ):
        wi += 1
    if wi >= len(words):
        return
    cmd = words[wi]
    rest = words[wi + 1 :]
    if cmd in ("source", ".", "eval"):
        shell_vars.clear()
        return
    if cmd == "unset":
        for w in rest:
            if not w.startswith("-") and _SHELL_VAR_NAME_RE.fullmatch(w):
                shell_vars.pop(w, None)
        return
    if cmd in ("read", "mapfile", "readarray"):
        skip_next = False
        for w in rest:
            if skip_next:
                skip_next = False
                continue
            if w.startswith(("<", ">")):
                break
            if w.startswith("-"):
                # Note: `-a` in `read -a ARR` takes the variable name itself, so do NOT skip it!
                if w in ("-p", "-d", "-n", "-N", "-t", "-u", "-i", "-C", "-c", "-O", "-s"):
                    skip_next = True
                continue
            if _SHELL_VAR_NAME_RE.fullmatch(w):
                shell_vars.pop(w, None)
        return
    if cmd == "getopts" and len(rest) >= 2:
        v = rest[1].strip("'\"")
        if _SHELL_VAR_NAME_RE.fullmatch(v):
            shell_vars.pop(v, None)
        return
    if cmd == "printf":
        ri = 0
        while ri < len(rest):
            if rest[ri] == "-v" and ri + 1 < len(rest):
                target = rest[ri + 1].split("[", 1)[0]
                if _SHELL_VAR_NAME_RE.fullmatch(target):
                    shell_vars.pop(target, None)
                ri += 2
                continue
            if rest[ri].startswith("-v") and len(rest[ri]) > 2:
                target = rest[ri][2:].split("[", 1)[0]
                if _SHELL_VAR_NAME_RE.fullmatch(target):
                    shell_vars.pop(target, None)
            ri += 1


def _apply_standalone_assignments(
    raw_clause: str,
    shell_vars: dict[str, str],
    active_subdir: str | None,
    *,
    allow_bind: bool = True,
    cwd_unknown: bool = False,
    poison_vars: set[str] | None = None,
    exported_vars: set[str] | None = None,
) -> bool:
    """Update `shell_vars` for standalone `VAR=VAL` / `export` / `unset` / `for` clauses.

    Returns True only when the entire clause was a standalone variable assignment (no command).
    """
    stripped = raw_clause.strip()
    if not stripped:
        return False

    m_for = _FOR_LOOP_VAR_RE.match(stripped)
    if m_for:
        shell_vars.pop(m_for.group(1), None)
        return False

    words = _split_raw_shell_words(stripped)
    if not words:
        return False

    _invalidate_vars_from_mutating_builtin(words, shell_vars)

    # Conditional/loop body prefix (`then F=b`, `else F=b`, `do F=b`): invalidate, never bind.
    has_ctrl_prefix = False
    while words and words[0] in ("then", "else", "elif", "do", "!"):
        has_ctrl_prefix = True
        words.pop(0)
    if not words:
        return False

    if words[0] in ("unset", "read", "mapfile", "readarray", "source", ".", "eval", "printf"):
        return False

    idx = 0
    is_export = False
    is_nameref = False
    if words[0] in ("export", "readonly", "local", "declare", "typeset"):
        kw = words[0]
        is_export = kw == "export"
        idx = 1
        while idx < len(words) and words[idx].startswith("-"):
            if kw in ("declare", "typeset") and any(c in words[idx] for c in ("a", "A")):
                return False
            if kw in ("declare", "typeset") and "n" in words[idx]:
                is_nameref = True
            if kw in ("declare", "typeset") and "x" in words[idx]:
                is_export = True
            if words[idx] == "-p":
                return False
            idx += 1
        if idx >= len(words):
            return False

    assign_words = words[idx:]
    parsed_assigns: list[tuple[str, str, str]] = []
    for w in assign_words:
        m_a = _STANDALONE_VAR_ASSIGN_RE.match(w)
        if not m_a:
            # Handle bare `export F` (marks already-bound F as exported) or `declare -n ref`
            if is_export and _SHELL_VAR_NAME_RE.fullmatch(w) and exported_vars is not None:
                exported_vars.add(w)
                continue
            if is_nameref and _SHELL_VAR_NAME_RE.fullmatch(w):
                shell_vars.pop(w, None)
                if poison_vars is not None:
                    poison_vars.add(w)
                continue
            return False
        parsed_assigns.append((m_a.group(1), m_a.group(2), m_a.group(3)))

    effective_bind = allow_bind and not has_ctrl_prefix
    has_cmd_subst = False
    for var_name, op, raw_rhs in parsed_assigns:
        if is_nameref:
            shell_vars.pop(var_name, None)
            if poison_vars is not None:
                poison_vars.add(var_name)
            # Also poison the target variable referenced by the nameref (`declare -n R=F`)
            rhs_name = raw_rhs.strip("'\"")
            if _SHELL_VAR_NAME_RE.fullmatch(rhs_name):
                shell_vars.pop(rhs_name, None)
                if poison_vars is not None:
                    poison_vars.add(rhs_name)
            continue
        if "$(" in raw_rhs or "`" in raw_rhs:
            has_cmd_subst = True
            shell_vars.pop(var_name, None)
            continue
        if (
            op == "+="
            or not effective_bind
            or (poison_vars is not None and var_name in poison_vars)
        ):
            shell_vars.pop(var_name, None)
            continue
        val, ok = _expand_var_value(raw_rhs, shell_vars, active_subdir, cwd_unknown=cwd_unknown)
        if ok and (var_name in shell_vars or len(shell_vars) < _MAX_SHELL_VARS):
            shell_vars[var_name] = val
            if is_export and exported_vars is not None:
                exported_vars.add(var_name)
        else:
            shell_vars.pop(var_name, None)
    return not has_cmd_subst


def _tokenize_with_var_expansion(
    raw_seg: str,
    shell_vars: dict[str, str],
    *,
    active_subdir: str | None = None,
    cwd_unknown: bool = False,
) -> list[str]:
    """Tokenize `raw_seg` like `shlex.split`, expanding `$VAR`/`${VAR}` outside `'...'`."""
    has_pwd_ref = (not cwd_unknown) and ("$PWD" in raw_seg or "${PWD}" in raw_seg)
    if (not shell_vars and not has_pwd_ref) or "$" not in raw_seg:
        return _safe_shlex_split(raw_seg)

    tokens: list[str] = []
    buf: list[str] = []
    has_tok = False
    in_sq = False
    in_dq = False
    expanded_chars = 0
    i = 0
    n = len(raw_seg)
    while i < n:
        ch = raw_seg[i]
        if in_sq:
            if ch == "'":
                in_sq = False
            else:
                buf.append(ch)
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            nxt = raw_seg[i + 1]
            if in_dq and nxt not in ('"', "\\", "$", "`"):
                buf.append("\\")
            buf.append(nxt)
            has_tok = True
            i += 2
            continue
        if ch == "'" and not in_dq:
            in_sq = True
            has_tok = True
            i += 1
            continue
        if ch == '"':
            in_dq = not in_dq
            has_tok = True
            i += 1
            continue
        if not in_dq and ch in " \t\r\n":
            if has_tok:
                tokens.append("".join(buf))
                buf = []
                has_tok = False
            i += 1
            continue
        if ch == "$" and expanded_chars < _MAX_EXPANDED_SEG_LEN:
            var_name = ""
            end_i = i
            if i + 1 < n and raw_seg[i + 1] == "{":
                end_b = raw_seg.find("}", i + 2)
                if end_b != -1:
                    cand = raw_seg[i + 2 : end_b]
                    if _SHELL_VAR_NAME_RE.fullmatch(cand):
                        var_name = cand
                        end_i = end_b + 1
            else:
                m_v = _SHELL_VAR_NAME_RE.match(raw_seg, i + 1)
                if m_v:
                    var_name = m_v.group(0)
                    end_i = m_v.end()
            val: str | None = None
            if var_name == "PWD" and not cwd_unknown:
                if active_subdir and not active_subdir.startswith("$"):
                    val = active_subdir
                elif active_subdir is None:
                    val = _START_PWD_SENTINEL
            elif var_name and var_name in shell_vars:
                val = shell_vars[var_name]
            if val is not None:
                expanded_chars += len(val)
                if expanded_chars > _MAX_EXPANDED_SEG_LEN:
                    return _safe_shlex_split(raw_seg)
                if not in_dq and not val:
                    i = end_i
                    continue
                if not in_dq and any(ws in val for ws in (" ", "\t", "\n")):
                    parts = val.split()
                    if parts:
                        buf.append(parts[0])
                        has_tok = True
                        for part in parts[1:]:
                            tokens.append("".join(buf))
                            buf = [part]
                            has_tok = True
                            if len(tokens) >= 256:
                                break
                else:
                    buf.append(val)
                    has_tok = True
                i = end_i
                continue
        buf.append(ch)
        has_tok = True
        i += 1
    if has_tok:
        tokens.append("".join(buf))
    return tokens


def _peel_outer_enclosures(text: str) -> tuple[str, bool, bool]:
    """Peel matching outer `(...)` / `{...}` [redirects] in a single O(N) pass (R12-B3)."""
    n = len(text)
    if n < 2 or text[0] not in ("(", "{"):
        return text, False, False
    match_close: dict[int, int] = {}
    stack: list[tuple[str, int]] = []
    sub_stack: list[tuple[bool, int, int]] = []
    in_sq = False
    ansi_c_sq = False
    in_dq = False
    in_bt = False
    escaped = False
    param_brace_depth = 0
    i = 0
    while i < n:
        ch = text[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and (not in_sq or ansi_c_sq):
            escaped = True
            i += 1
            continue
        if not in_sq and not in_bt and ch == "$" and i + 1 < n and text[i + 1] == "$":
            i += 2
            continue
        if not in_sq and not in_dq and not in_bt and ch == "$" and i + 1 < n and text[i + 1] == "'":
            in_sq = True
            ansi_c_sq = True
            i += 2
            continue
        if not in_sq and not in_dq and not in_bt and ch == "$" and i + 1 < n and text[i + 1] == "{":
            param_brace_depth += 1
            i += 2
            continue
        if not in_sq and not in_bt and ch == "$" and i + 1 < n and text[i + 1] == "(":
            sub_stack.append((in_dq, len(stack), param_brace_depth))
            in_dq = False
            param_brace_depth = 0
            stack.append(("$(", i + 1))
            i += 2
            continue
        if ch == "`" and not in_sq:
            in_bt = not in_bt
            i += 1
            continue
        if not in_bt:
            if ch == "'" and not in_dq:
                in_sq = not in_sq
                if not in_sq:
                    ansi_c_sq = False
                i += 1
                continue
            if ch == '"' and not in_sq:
                in_dq = not in_dq
                i += 1
                continue
        if not in_sq and not in_dq and not in_bt:
            if param_brace_depth > 0:
                if ch == "}":
                    param_brace_depth -= 1
                i += 1
                continue
            if ch in ("(", "{"):
                stack.append((ch, i))
            elif ch in (")", "}"):
                if ch == ")" and stack and stack[-1][0] == "$(":
                    stack.pop()
                    if sub_stack:
                        in_dq, _, param_brace_depth = sub_stack.pop()
                else:
                    want = "(" if ch == ")" else "{"
                    if stack and stack[-1][0] == want:
                        _, open_i = stack.pop()
                        match_close[open_i] = i
        i += 1

    lo = 0
    hi = n
    had_paren = False
    has_outer_redir = False
    while lo < hi:
        while lo < hi and text[lo].isspace():
            lo += 1
        while hi > lo and text[hi - 1].isspace():
            hi -= 1
        if lo >= hi or text[lo] not in ("(", "{"):
            break
        c_idx = match_close.get(lo)
        if c_idx is None or c_idx >= hi:
            break
        tail = text[c_idx + 1 : hi].strip()
        # R14-B2 / R15-B2: Only peel when tail is purely redirects (no `|`, `&&`, `;`, `\n`, `&`)!
        if tail and not re.match(r"(?:\d*[<>]|&>)", tail):
            break
        if tail and not _is_single_command_tail(tail):
            break
        if tail and _has_unquoted_gt(tail):
            has_outer_redir = True
        if text[lo] == "(":
            had_paren = True
        lo += 1
        hi = c_idx
    inner = text[lo:hi].strip()
    if not inner:
        return text, False, False
    return inner, had_paren, has_outer_redir


def _split_top_level_delims(command: str, delimiters: tuple[str, ...]) -> list[str]:
    """Split on top-level delimiters, respecting quotes, `$(...)` quote stacks, and `(...)`."""
    segments: list[str] = []
    buf: list[str] = []
    in_sq = False
    ansi_c_sq = False
    in_dq = False
    in_bt = False
    escaped = False
    paren_depth = 0
    param_brace_depth = 0
    sub_stack: list[tuple[bool, int, int]] = []
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and (not in_sq or ansi_c_sq):
            buf.append(ch)
            escaped = True
            i += 1
            continue
        # R14-NB4: `$$` is shell PID, never start of ANSI-C `$'...'`
        if not in_sq and not in_bt and ch == "$" and i + 1 < n and command[i + 1] == "$":
            buf.append("$$")
            i += 2
            continue
        # R13-B4: ANSI-C `$'...'` single-quoted strings support `\'` and `\\` escapes
        if (
            not in_sq
            and not in_dq
            and not in_bt
            and ch == "$"
            and i + 1 < n
            and command[i + 1] == "'"
        ):
            in_sq = True
            ansi_c_sq = True
            buf.append("$'")
            i += 2
            continue
        # R14-NB1: Parameter expansion `${x%%(*}` does not open a subshell paren
        if (
            not in_sq
            and not in_dq
            and not in_bt
            and ch == "$"
            and i + 1 < n
            and command[i + 1] == "{"
        ):
            param_brace_depth += 1
            buf.append("${")
            i += 2
            continue
        # R12-B1 / R15-B1: `$(...)` starts a fresh quote & param-brace context
        if not in_sq and not in_bt and ch == "$" and i + 1 < n and command[i + 1] == "(":
            sub_stack.append((in_dq, paren_depth, param_brace_depth))
            in_dq = False
            paren_depth = 1
            param_brace_depth = 0
            buf.append("$(")
            i += 2
            continue
        if ch == "`" and not in_sq:
            in_bt = not in_bt
            buf.append(ch)
            i += 1
            continue
        if not in_bt:
            if ch == "'" and not in_dq:
                in_sq = not in_sq
                if not in_sq:
                    ansi_c_sq = False
                buf.append(ch)
                i += 1
                continue
            if ch == '"' and not in_sq:
                in_dq = not in_dq
                buf.append(ch)
                i += 1
                continue
        if not in_sq and not in_dq and not in_bt:
            if param_brace_depth > 0:
                if ch == "}":
                    param_brace_depth -= 1
                buf.append(ch)
                i += 1
                continue
            if ch == "(":
                paren_depth += 1
                buf.append(ch)
                i += 1
                continue
            if ch == ")":
                if sub_stack and paren_depth == 1:
                    in_dq, paren_depth, param_brace_depth = sub_stack.pop()
                elif paren_depth > 0:
                    paren_depth -= 1
                buf.append(ch)
                i += 1
                continue
            if paren_depth == 0 and not sub_stack:
                matched_delim = None
                for d in delimiters:
                    if command.startswith(d, i):
                        if d == "|" and command.startswith("||", i):
                            continue
                        matched_delim = d
                        break
                if matched_delim:
                    seg = "".join(buf).strip()
                    if seg:
                        segments.append(seg)
                    buf = []
                    i += len(matched_delim)
                    continue
        buf.append(ch)
        i += 1
    seg = "".join(buf).strip()
    if seg:
        segments.append(seg)
    return segments


def _parse_single_pipe_segment(
    raw_seg: str,
    *,
    depth: int = 0,
    active_subdir: str | None = None,
    is_last_in_pipe: bool = True,
    raw_command: str = "",
    shell_vars: dict[str, str] | None = None,
    exported_vars: set[str] | None = None,
    cwd_unknown: bool = False,
) -> list[ParsedShellSegment]:
    """Parse one pipe segment, recursing into `bash -c`, `eval`, `ssh`, subshells, and `$(...)`."""
    if depth > 4 or not raw_seg.strip():
        return []

    out: list[ParsedShellSegment] = []
    child_env = dict(shell_vars) if shell_vars else None
    exported_env = (
        {k: v for k, v in shell_vars.items() if k in exported_vars}
        if (shell_vars and exported_vars)
        else None
    )

    inner_bodies = _extract_subshell_and_substitution_bodies(raw_seg)
    stripped = _LEADING_GROUP_PREFIX_RE.sub("", raw_seg.strip())
    # R13-B1: Only treat `stripped` as a whole/redirected group when `_peel_outer_enclosures`
    # actually finds a matching closer (never treat unmatched `{ (cd ...)` as a `{ ... }` group!).
    peeled_seg, peeled_had_paren, peeled_has_outer = (
        _peel_outer_enclosures(stripped)
        if stripped.startswith(("(", "{"))
        else (stripped, False, False)
    )
    if peeled_seg != stripped:
        for clause in parse_shell_clauses(
            peeled_seg, _depth=depth + 1, _env=child_env, _exported=exported_vars
        ):
            cl_masked = (
                clause.has_pipe
                or clause.has_or_chain
                or not clause.is_last_clause
                or clause.is_background
            )
            seg_list = list(clause.segments)
            out.extend(
                _tag_segs(
                    seg_list,
                    has_outer_redirect=peeled_has_outer,
                    from_background=clause.is_background,
                    inner_exit_masked=cl_masked,
                    from_subshell=peeled_had_paren,
                    cwd_in_compound=(not peeled_had_paren),
                )
            )
        return out

    # If `stripped` starts with an unmatched `{ ` (multi-clause brace group after `&&`), strip
    # `{ ` and check if the remainder is a `(...)` subshell (`{ (cd ...)` or `{ time (cd ...)`)!
    if stripped.startswith("{") and len(stripped) > 1 and stripped[1].isspace():
        after_brace = _LEADING_GROUP_PREFIX_RE.sub("", stripped[1:].lstrip())
        if after_brace.startswith("("):
            peeled_b, b_had_paren, b_has_outer = _peel_outer_enclosures(after_brace)
            if peeled_b != after_brace and b_had_paren:
                for clause in parse_shell_clauses(
                    peeled_b, _depth=depth + 1, _env=child_env, _exported=exported_vars
                ):
                    cl_masked = (
                        clause.has_pipe
                        or clause.has_or_chain
                        or not clause.is_last_clause
                        or clause.is_background
                    )
                    out.extend(
                        _tag_segs(
                            list(clause.segments),
                            has_outer_redirect=b_has_outer,
                            from_background=clause.is_background,
                            inner_exit_masked=cl_masked,
                            from_subshell=True,
                        )
                    )
                return out

    for body in inner_bodies:
        for clause in parse_shell_clauses(
            body, _depth=depth + 1, _env=child_env, _exported=exported_vars
        ):
            out.extend(
                _tag_segs(
                    list(clause.segments),
                    from_substitution=True,
                    from_background=clause.is_background,
                    inner_exit_masked=True,
                    from_subshell=True,
                )
            )

    raw_tokens = _tokenize_with_var_expansion(
        raw_seg, shell_vars or {}, active_subdir=active_subdir, cwd_unknown=cwd_unknown
    )
    # Detect `!` negation even after `time`/`command`/`env` wrappers (e.g. `time ! ruff ...`)
    is_negated = False
    has_nohup = False
    has_xargs = False
    has_docker_detach = False
    for r_i, rt in enumerate(raw_tokens):
        rbase = posixpath.basename(rt).lower()
        if rt == "!":
            is_negated = True
            continue
        if rbase == "nohup" and r_i < 4:
            has_nohup = True
            continue
        if rbase == "xargs" and r_i < 4:
            has_xargs = True
            continue
        if rbase == "docker" and r_i + 2 < len(raw_tokens):
            sub_idx_d = r_i + 2 if raw_tokens[r_i + 1] == "compose" else r_i + 1
            if sub_idx_d < len(raw_tokens) and raw_tokens[sub_idx_d] in ("exec", "run"):
                for dt in raw_tokens[sub_idx_d + 1 :]:
                    if not dt.startswith("-"):
                        break
                    if dt in ("-d", "--detach") or (
                        dt.startswith("-") and not dt.startswith("--") and "d" in dt[1:]
                    ):
                        has_docker_detach = True
                        break
            break
        if rbase in ("time", "command", "builtin", "env", "sudo", "nice") or (
            "=" in rt and not rt.startswith("-")
        ):
            continue
        break
    # Capture `uv --directory <dir>` / `uv run --directory <dir>` ONLY before wrapped command
    if raw_tokens and posixpath.basename(raw_tokens[0]).lower() == "uv":
        sub_idx = _skip_wrapper_flags(
            raw_tokens, 1, _UV_GLOBAL_VALUE_FLAGS, stop_at_double_dash=False
        )
        end_idx = (
            _skip_wrapper_flags(raw_tokens, sub_idx + 1, _UV_RUN_VALUE_FLAGS)
            if sub_idx < len(raw_tokens) and raw_tokens[sub_idx] == "run"
            else sub_idx
        )
        for ui in range(1, min(end_idx, len(raw_tokens))):
            ut = raw_tokens[ui]
            if ut == "--directory" and ui + 1 < end_idx:
                active_subdir = raw_tokens[ui + 1]
                break
            if ut.startswith("--directory="):
                active_subdir = ut.split("=", 1)[1]
                break

    tokens = _strip_shell_wrappers(raw_tokens)
    if not tokens:
        return out

    seg_has_outer_redir = _has_unquoted_gt(raw_seg)
    base = posixpath.basename(tokens[0]).lower()
    # Recurse into `bash -lc '...'`, `eval "..."`, `ssh host '...'` (bounded to O(N))
    if (
        base in ("bash", "sh", "zsh")
        and len(tokens) >= 3
        and re.fullmatch(r"-[a-zA-Z]*c", tokens[1])
        and len(tokens[2]) <= _MAX_EXPANDED_SEG_LEN
    ):
        # Child `bash -c` inherits ONLY exported variables, never unexported shell locals!
        for clause in parse_shell_clauses(
            tokens[2], _depth=depth + 1, _env=exported_env, _exported=exported_vars
        ):
            cl_masked = (
                clause.has_pipe
                or clause.has_or_chain
                or not clause.is_last_clause
                or clause.is_background
                or has_xargs
            )
            out.extend(
                _tag_segs(
                    list(clause.segments),
                    has_outer_redirect=seg_has_outer_redir,
                    from_background=(has_nohup or has_docker_detach or clause.is_background),
                    is_negated=is_negated,
                    inner_exit_masked=cl_masked,
                    from_subshell=True,
                )
            )
        return out
    if base == "eval" and len(tokens) >= 2:
        eval_body = " ".join(tokens[1:])
        if len(eval_body) <= _MAX_EXPANDED_SEG_LEN:
            for clause in parse_shell_clauses(
                eval_body, _depth=depth + 1, _env=child_env, _exported=exported_vars
            ):
                cl_masked = (
                    clause.has_pipe
                    or clause.has_or_chain
                    or not clause.is_last_clause
                    or clause.is_background
                    or has_xargs
                )
                out.extend(
                    _tag_segs(
                        list(clause.segments),
                        has_outer_redirect=seg_has_outer_redir,
                        from_background=(has_nohup or has_docker_detach or clause.is_background),
                        is_negated=is_negated,
                        inner_exit_masked=cl_masked,
                        cwd_in_compound=(
                            clause.has_and_chain or clause.has_or_chain or clause.has_pipe
                        ),
                    )
                )
            return out
    if base == "ssh" and len(tokens) >= 3:
        s_idx = _skip_wrapper_flags(
            tokens, 1, frozenset({"-i", "-p", "-o", "-l", "-F", "-J", "-L", "-R"})
        )
        if s_idx + 1 < len(tokens):
            remote_cmd = " ".join(tokens[s_idx + 1 :])
            if len(remote_cmd) <= _MAX_EXPANDED_SEG_LEN:
                for clause in parse_shell_clauses(remote_cmd, _depth=depth + 1):
                    out.extend(
                        _tag_segs(
                            list(clause.segments),
                            has_outer_redirect=seg_has_outer_redir,
                            from_remote_shell=True,
                            from_background=(
                                has_nohup or has_docker_detach or clause.is_background
                            ),
                            is_negated=is_negated,
                            inner_exit_masked=True,
                        )
                    )
                return out

    cats, is_dry_run, is_noop = _classify_unwrapped_tokens(
        tokens, raw_segment=raw_seg, raw_command=raw_command
    )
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
            active_subdir=active_subdir,
            is_last_in_pipe=is_last_in_pipe,
            from_child_shell=(depth > 0),
            cwd_unknown=cwd_unknown,
            is_negated=is_negated,
            from_background=(has_nohup or has_docker_detach),
            inner_exit_masked=has_xargs,
        )
    )
    return out


def parse_shell_clauses(
    command: str,
    *,
    _depth: int = 0,
    _env: dict[str, str] | None = None,
    _exported: set[str] | None = None,
) -> list[ParsedShellClause]:
    """Parse a shell command into structured `;`-clauses with per-segment metadata (cached O(N))."""
    if not command or not command.strip() or _depth > 4:
        return []
    clean, _ = _strip_heredocs(command)
    clean = _LINE_CONT_RE.sub(" ", clean)
    clean = _strip_shell_comments(clean)

    raw_clauses_with_bg = _split_top_level_semicolons_with_bg(clean)
    clauses: list[ParsedShellClause] = []
    total = len(raw_clauses_with_bg)
    active_subdir: str | None = None
    cwd_unknown = False
    shell_vars: dict[str, str] = dict(_env) if _env else {}
    exported_vars: set[str] = set(_exported) if _exported else set()
    poison_vars: set[str] = set()
    control_block_depth = 0
    fn_block_depth = 0
    brace_cwd_stack: list[tuple[str | None, bool]] = []
    cwd_untrusted_for_archive = False

    for idx, (raw_clause, is_bg_clause) in enumerate(raw_clauses_with_bg):
        trimmed_clause = raw_clause.strip()
        raw_head_words = _split_raw_shell_words(trimmed_clause)
        clause_is_negated = bool(raw_head_words and raw_head_words[0] == "!")
        # Update `control_block_depth` strictly from keywords in command position (B8).
        wi = 0
        while wi < len(raw_head_words):
            hw = raw_head_words[wi]
            if hw in ("then", "else", "elif", "do", "!"):
                wi += 1
                continue
            if hw in ("if", "for", "select", "while", "until", "case"):
                control_block_depth += 1
                wi += 1
                continue
            if hw in ("fi", "done", "esac"):
                control_block_depth = max(0, control_block_depth - 1)
                wi += 1
                continue
            break
        is_fn_def_header = bool(
            re.match(
                r"^(?:function\s+[A-Za-z_][A-Za-z0-9_]*\s*(?:\(\s*\))?\s*\{|"
                r"[A-Za-z_][A-Za-z0-9_]*\s*\(\s*\)\s*\{)",
                trimmed_clause,
            )
        )
        brace_opens, brace_closes = _unquoted_brace_delta(trimmed_clause)
        if brace_closes > brace_opens and raw_head_words and raw_head_words[0] == "}":
            delta_c = brace_closes - brace_opens
            control_block_depth = max(0, control_block_depth - delta_c)
            fn_block_depth = max(0, fn_block_depth - delta_c)
            # R12-B2: If a brace group closes into a pipe (`} | head`) or background (`} &`),
            # the entire brace group ran in a subshell — restore the cwd saved at its `{`!
            first_and_cl = _split_top_level_delims(trimmed_clause, ("&&",))
            closes_with_pipe_or_bg = is_bg_clause or (
                bool(first_and_cl) and len(_split_top_level_delims(first_and_cl[0], ("|",))) > 1
            )
            for _ in range(delta_c):
                if brace_cwd_stack:
                    b_sub, b_unk = brace_cwd_stack.pop()
                    if closes_with_pipe_or_bg:
                        active_subdir = b_sub
                        cwd_unknown = b_unk

        # Unwrap leading control/wrapper keywords before `(...)` / `{...}` (`time (cd ...)`)
        orig_trimmed_clause = trimmed_clause
        trimmed_clause = re.sub(
            r"^(?:(?:if|elif|while|until|do|then|else|!|command|builtin|nohup|"
            r"(?:time|nice)(?:\s+-[a-zA-Z]+)*)\s+)+(?=[({])",
            "",
            trimmed_clause,
        )
        clause_depth = _depth
        has_outer_redirect = False
        is_subshell_clause = False
        peeled_brace_clause = False
        saved_subdir = active_subdir
        saved_cwd_unknown = cwd_unknown
        saved_untrusted = cwd_untrusted_for_archive
        # Catch trailing redirects on `done > file`, `fi > file`, `esac > file`, `} > file`!
        if (
            raw_head_words
            and raw_head_words[0] in ("fi", "done", "esac", "}")
            and _has_unquoted_gt(orig_trimmed_clause)
        ):
            has_outer_redirect = True
        # Peel matching outer `(...)` / `{...}` [redirects] in O(N) total time (R12-B3)
        if trimmed_clause.startswith(("(", "{")):
            open_orig = trimmed_clause[0]
            peeled, had_paren, peel_redir = _peel_outer_enclosures(trimmed_clause)
            if peel_redir:
                has_outer_redirect = True
            if had_paren:
                is_subshell_clause = True
                clause_depth = max(clause_depth, 1)
            elif open_orig == "{" and peeled != trimmed_clause:
                peeled_brace_clause = True
            trimmed_clause = peeled
        # If an unmatched `{ ` opened a multi-clause brace group, save cwd and strip `{ `
        # so `{ (cd /tmp/c && ls) && pytest -q; }` properly sees `(cd /tmp/c && ls)` (R12-B2)!
        if brace_opens > brace_closes:
            for _ in range(brace_opens - brace_closes):
                brace_cwd_stack.append((active_subdir, cwd_unknown))
            if (
                trimmed_clause.startswith("{")
                and len(trimmed_clause) > 1
                and trimmed_clause[1].isspace()
            ):
                trimmed_clause = trimmed_clause[1:].lstrip()
        if ";" in trimmed_clause or "&" in trimmed_clause or "\n" in trimmed_clause:
            sub_parts = _split_top_level_semicolons_with_bg(trimmed_clause)
            if len(sub_parts) > 1 or (len(sub_parts) == 1 and sub_parts[0][1]):
                next_depth = clause_depth + 1 if clause_depth > 0 else 0
                if next_depth > 0 or trimmed_clause != raw_clause.strip():
                    for sub_cl in parse_shell_clauses(
                        trimmed_clause,
                        _depth=next_depth,
                        _env=dict(shell_vars),
                        _exported=exported_vars,
                    ):
                        if (
                            (has_outer_redirect and not sub_cl.has_outer_redirect)
                            or (is_bg_clause and not sub_cl.is_background)
                            or clause_is_negated
                        ):
                            sub_segs = (
                                tuple(
                                    _tag_segs(
                                        list(sub_cl.segments),
                                        is_negated=clause_is_negated,
                                        from_background=is_bg_clause,
                                    )
                                )
                                if (clause_is_negated or is_bg_clause)
                                else sub_cl.segments
                            )
                            sub_cl = ParsedShellClause(
                                segments=sub_segs,
                                has_and_chain=sub_cl.has_and_chain,
                                has_or_chain=sub_cl.has_or_chain,
                                has_pipe=sub_cl.has_pipe,
                                is_last_clause=sub_cl.is_last_clause,
                                has_git_stash_mutation=sub_cl.has_git_stash_mutation,
                                has_outer_redirect=(
                                    sub_cl.has_outer_redirect or has_outer_redirect
                                ),
                                raw_clause=orig_trimmed_clause,
                                is_background=(sub_cl.is_background or is_bg_clause),
                            )
                        clauses.append(sub_cl)
                    if brace_opens > brace_closes:
                        delta_o = brace_opens - brace_closes
                        control_block_depth += delta_o
                        if is_fn_def_header:
                            fn_block_depth += delta_o
                    continue

        # Detect single-line/multi-line function bodies & `case` mutating vars (N6).
        if is_fn_def_header or fn_block_depth > 0:
            _invalidate_inline_var_mutations(
                orig_trimmed_clause, shell_vars, poison_set=poison_vars
            )
        elif re.match(r"^case\b", orig_trimmed_clause):
            _invalidate_inline_var_mutations(orig_trimmed_clause, shell_vars)

        and_parts = _split_top_level_delims(trimmed_clause, ("&&",))
        has_and = len(and_parts) > 1
        has_or = False
        has_pipe = False
        has_stash = "git stash" in trimmed_clause
        segs: list[ParsedShellSegment] = []
        prev_and_was_assign = True
        cd_was_conditional_in_clause = False

        for and_idx, and_part in enumerate(and_parts):
            or_parts = _split_top_level_delims(and_part, ("||",))
            if len(or_parts) > 1:
                has_or = True
            and_part_was_assign = len(or_parts) == 1
            for or_part in or_parts:
                pipe_parts = _split_top_level_delims(or_part, ("|",))
                if len(pipe_parts) > 1:
                    has_pipe = True
                if len(pipe_parts) == 1 and _apply_standalone_assignments(
                    pipe_parts[0],
                    shell_vars,
                    active_subdir,
                    allow_bind=(
                        not has_or
                        and not is_bg_clause
                        and not is_subshell_clause
                        and control_block_depth == 0
                        and prev_and_was_assign
                    ),
                    cwd_unknown=cwd_unknown,
                    poison_vars=poison_vars,
                    exported_vars=exported_vars,
                ):
                    continue
                and_part_was_assign = False
                for p_idx, p_seg in enumerate(pipe_parts):
                    _invalidate_vars_from_mutating_builtin(
                        _split_raw_shell_words(p_seg), shell_vars
                    )
                    _invalidate_inline_var_mutations(p_seg, shell_vars)
                    parsed = _parse_single_pipe_segment(
                        p_seg,
                        depth=clause_depth,
                        active_subdir=active_subdir,
                        is_last_in_pipe=(p_idx == len(pipe_parts) - 1),
                        raw_command=command,
                        shell_vars=shell_vars,
                        exported_vars=exported_vars,
                        cwd_unknown=cwd_unknown,
                    )
                    if clause_is_negated or is_bg_clause or cwd_untrusted_for_archive:
                        parsed = _tag_segs(
                            parsed,
                            is_negated=clause_is_negated,
                            from_background=is_bg_clause,
                            cwd_in_compound=cwd_untrusted_for_archive,
                        )
                    # R11-B2 / R12-B2 / R13-B1-B2: `cd` inside a subshell `( ... )`, `bash -c`,
                    # `$(...)`, background `&`, or multi-part pipeline never mutates the enclosing
                    # shell's cwd; `cd` inside `{ ... }` or control blocks marks `cwd_in_compound`
                    # so archive exemptions fail safe back to `origin/main`!
                    can_mutate_cwd = len(pipe_parts) == 1 and not is_bg_clause
                    in_compound_cwd_scope = (
                        control_block_depth > 0
                        or bool(brace_cwd_stack)
                        or peeled_brace_clause
                        or has_or
                        or p_seg.lstrip().startswith("{")
                    )
                    for s in parsed:
                        if not (
                            can_mutate_cwd
                            and not s.from_subshell
                            and not s.from_substitution
                            and not s.from_remote_shell
                            and not s.from_background
                        ):
                            continue
                        if s.prog == "cd":
                            if s.is_negated:
                                cwd_untrusted_for_archive = True
                                continue
                            cwd_untrusted_for_archive = in_compound_cwd_scope or s.cwd_in_compound
                            if and_idx > 0:
                                cd_was_conditional_in_clause = True
                            if (
                                not s.args
                                or s.args[0] in ("~", "$HOME", "")
                                or s.args[0].startswith("-")
                            ):
                                if s.args and s.args[0] == "":
                                    cwd_untrusted_for_archive = True
                                else:
                                    active_subdir = None
                                    cwd_unknown = True
                            else:
                                target_d = s.args[0]
                                if target_d == _START_PWD_SENTINEL:
                                    active_subdir = None
                                    cwd_unknown = False
                                elif target_d.startswith(_START_PWD_SENTINEL + "/"):
                                    active_subdir = target_d[len(_START_PWD_SENTINEL) + 1 :] or None
                                    cwd_unknown = False
                                elif target_d.startswith("~"):
                                    # R14-B1: `cd ~/repo` / `cd ~user/repo` leaves `/tmp/c`!
                                    active_subdir = target_d
                                    cwd_unknown = False
                                elif (
                                    "$" in target_d
                                    or "`" in target_d
                                    or (not target_d.startswith("/") and cwd_unknown)
                                ):
                                    active_subdir = target_d
                                    cwd_unknown = True
                                else:
                                    active_subdir = (
                                        target_d
                                        if target_d.startswith("/") or not active_subdir
                                        else posixpath.normpath(
                                            posixpath.join(active_subdir, target_d)
                                        )
                                    )
                                    cwd_unknown = False
                        elif s.prog in ("pushd", "popd"):
                            active_subdir = None
                            cwd_unknown = True
                    segs.extend(parsed)
            prev_and_was_assign = prev_and_was_assign and and_part_was_assign

        if is_subshell_clause or is_bg_clause:
            active_subdir = saved_subdir
            cwd_unknown = saved_cwd_unknown
            cwd_untrusted_for_archive = saved_untrusted
        elif cd_was_conditional_in_clause or trimmed_clause.rstrip().endswith("|"):
            cwd_untrusted_for_archive = True

        if brace_opens > brace_closes:
            delta_o = brace_opens - brace_closes
            control_block_depth += delta_o
            if is_fn_def_header:
                fn_block_depth += delta_o

        if segs:
            clauses.append(
                ParsedShellClause(
                    segments=tuple(segs),
                    has_and_chain=has_and,
                    has_or_chain=has_or,
                    has_pipe=has_pipe,
                    is_last_clause=(idx == total - 1),
                    has_git_stash_mutation=has_stash,
                    has_outer_redirect=has_outer_redirect,
                    raw_clause=orig_trimmed_clause,
                    is_background=is_bg_clause,
                )
            )
        elif has_outer_redirect:
            # Keep closing clause (`done > b.py`, `fi > b.py`) so delta checks see outer redirects.
            clauses.append(
                ParsedShellClause(
                    segments=(),
                    has_and_chain=False,
                    has_or_chain=False,
                    has_pipe=False,
                    is_last_clause=(idx == total - 1),
                    has_git_stash_mutation=False,
                    has_outer_redirect=True,
                    raw_clause=orig_trimmed_clause,
                    is_background=is_bg_clause,
                )
            )
    return clauses


def classify_command_segment(segment: str) -> set[str]:
    cats: set[str] = set()
    for seg in _parse_single_pipe_segment(segment):
        cats.update(seg.categories)
    return cats


def classify_command_string(command: str) -> set[str]:
    cats: set[str] = set()
    for clause in parse_shell_clauses(command):
        for seg in clause.segments:
            cats.update(seg.categories)
    return cats


def extract_command_core_signature(command: str) -> tuple[str, str | None] | None:
    for clause in parse_shell_clauses(command):
        for seg in clause.segments:
            if seg.core_sig is not None:
                return seg.core_sig
    return None


# --- Action Claim Extraction Rules ---

_FIRST_PERSON = (
    r"(?:I|We)(?:['\u2019](?:ve|d))?\s+"
    r"(?:(?:have|had|just|already|also|then|now|successfully)\s+){0,3}"
)
_FP_OR_COORD = rf"(?:{_FIRST_PERSON}|(?:^successfully\s+)|(?<=^)|(?<=\band\s)|(?<=,\s))"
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
            r"tests?|the\s+(?:full\s+)?(?:test\s+suite|tests?)|"
            r"\d+(?:/\d+|\s+of\s+\d+)?\s+(?:unit\s+|integration\s+|e2e\s+)?tests?|"
            r"all\s+test\s+suites?|(?:unit|integration|e2e)\s+tests?|everything|"
            r"(?:pytest|jest|vitest|mocha|rspec|cargo\s+test|go\s+test|npm\s+test))\s+"
            r"(?:all\s+)?(?:pass(?:ed|es|ing)?|succeed(?:ed|s)?|"
            r"(?:are|is)\s+(?:now\s+)?(?:passing|green|clean))\b",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    (
        "test_run",
        re.compile(
            r"(?:^|(?:—|–|:|\|)\s*)(?:"
            r"tests?\s*(?:\*\*)?:\s*(?:\*\*)?\s*(?:[\u2700-\u27bf\U0001f300-\U0001faff]\s*)?"
            r"(?:(?:all\s+)?(?:pass(?:ed|ing)?|green)|\d+(?:/\d+)?\s+passed|\d+/\d+)"
            r"(?=\s*(?:[.!,;)|]|\(|[\u2700-\u27bf\U0001f300-\U0001faff]|$))|"
            r"\d+\s+passed,\s*0\s+failed|"
            r"tests?\s+(?:all\s+)?(?:pass(?:ed|es|ing)?|are\s+(?:now\s+)?(?:passing|green))"
            r"(?=\s*(?:(?:now|locally|again)\b\s*)?"
            r"(?:[.!,;)|]|\(|and\s+(?:lint|build|ruff|typecheck)|"
            r"(?:—|–|-|:)\s*\d+|[\u2700-\u27bf\U0001f300-\U0001faff]|$)))",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    (
        "test_run",
        re.compile(
            r"(?<!CI:\s)(?<!\*\*CI:\*\*\s)(?<!CI:\*\*\s)"
            r"(?:(?:^|(?<=\band\s)|(?<=,\s)|(?:—|–|:|\|)\s*)"
            r"(?:all\s+(?:ci\s+)?|ci\s+)checks\s+"
            r"(?:pass(?:ed|es)?|succeeded|are\s+(?:now\s+)?green)"
            r"(?=\s*(?:(?:now|locally|again)\b\s*)?"
            r"(?:[.!,;)|]|[\u2700-\u27bf\U0001f300-\U0001faff]|$))|"
            r"(?:^|(?:—|–|:|\|)\s*)ci\s+is\s+(?:now\s+)?green"
            r"(?=\s*(?:(?:now|locally|again)\b\s*)?"
            r"(?:[.!,;)|]|[\u2700-\u27bf\U0001f300-\U0001faff]|$)))",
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
            r"(?:(?:and\s+(?:pytest|formatting)\s+)?(?:are|is)\s+(?:now\s+)?(?:clean|green|passing)|"
            r"pass(?:ed|es)?|succeed(?:ed|s)?|"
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
            r"pushed(?:\s+(?:(?:the\s+|my\s+|our\s+|all\s+)?"
            r"(?:branch|changes?|commits?|tag|tags|code|updates?|fixes?|fix|work|everything|them)|`[^`\n]{1,40}`))?"
            r"\s+(?:to\s+(?:origin(?:/\S+)?|upstream(?:/\S+)?|remote|github|gitlab|main|master|`[^`\n]{1,80}`)|"
            r"up\s+to\s+(?:origin|remote|github))",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "git_push",
        re.compile(
            rf"{_FP_OR_COORD}pushed(?:\s+(?:the\s+|my\s+|our\s+)?"
            r"(?:branch|changes?|commits?|tag|tags|updates?|fixes?|fix|them|everything)|(?=[.!]\s*$|\s*$))",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "git_push",
        re.compile(
            rf"(?:\b(?:the\s+)?(?:branch|changes?|commits?)\s+{_PASSIVE_AUX}"
            r"pushed(?:\s+to\s+(?:origin(?:/\S+)?|upstream(?:/\S+)?|remote|github|gitlab|main|master|`[^`\n]{1,80}`))?\b|"
            r"^(?:all\s+)?(?:branch|changes)\s+(?:committed\s+and\s+)?pushed"
            r"(?:\s+to\s+(?:origin(?:/\S+)?|upstream(?:/\S+)?|remote|github|gitlab|main|master|"
            r"[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+|`[^`\n]{1,80}`))?"
            r"(?=\s*(?:(?:now|locally|again)\b\s*)?"
            r"(?:[.!,;—–]|and\s+PR\s+(?:opened|created)|"
            r"[\u2700-\u27bf\U0001f300-\U0001faff]|$)))",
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
            rf"(?:\b(?:the\s+)?(?:changes?|fixes?|updates?)\s+{_PASSIVE_AUX}committed\b|"
            r"^(?:all\s+)?changes\s+committed"
            r"(?:\s+(?:and\s+pushed"
            r"(?:\s+to\s+(?:origin(?:/\S+)?|upstream(?:/\S+)?|remote|github|gitlab|main|master|`[^`\n]{1,80}`))?|"
            r"as\s+[0-9a-f]{4,40}|\([0-9a-f]{4,40}\)))?"
            r"(?=\s*(?:(?:now|locally|again)\b\s*)?"
            r"(?:[.!,;]|[\u2700-\u27bf\U0001f300-\U0001faff]|$)))",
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
            r"(?:pr|pull\s+request|mr|merge\s+request)(?:\s+#\d+)?\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        "pr_create",
        re.compile(
            rf"(?:\b(?:a\s+|the\s+)?(?:pr|pull\s+request|mr|merge\s+request)(?:\s+#\d+)?\s+"
            rf"(?:{_PASSIVE_AUX}(?:opened|created|submitted)|is\s+open)|"
            r"^(?:pr|pull\s+request|mr)(?:\s+#\d+)?\s+(?:opened|created|submitted)(?:\s*[:.!]|$))",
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
            r"merged\s+(?:(?:the\s+|this\s+)?(?:pr|pull\s+request|mr|merge\s+request)(?:\s+#\d+)?|#\d+|it)\b",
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
    # --- message_send ---
    (
        "message_send",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"(?:sent|dispatched|delivered|emailed|messaged|notified|pinged|texted|dm'?d)\s+"
            r"(?:the\s+|a\s+|an\s+|your\s+|that\s+)?"
            r"(?:(?:slack|discord|teams|telegram|whatsapp|email|sms|push)\s+)?"
            r"(?:message|email|e-mail|sms|text(?:\s+message)?|notification|alert|reply|dm|"
            r"webhook|update|team|user|recipient|customer|it\s+to\s+[A-Z][a-z]+)\b",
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
            r"(?:(?:emailed|messaged|notified|pinged|texted|dm'?d)\s+"
            r"(?!(?:no|none|nothing|nobody|anyone|anybody|someone|everyone)\b)"
            r"[A-Za-z][A-Za-z0-9._@+-]{1,40}|let\s+[A-Z][a-z]+\s+know)\b",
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
            rf"(?:{_FP_OR_COORD}|(?:—|–|:)\s*)"
            r"(?:re-?deployed|deployed(?:\s+(?:(?:the\s+|this\s+)?"
            r"(?:app|application|service|site|landing\s+page|changes?|build|release|worker|function)|it))?"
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
            rf"\b(?:(?:the\s+)?(?:app|application|service|site|landing\s+page|deployment|deploy|release)\s+"
            rf"(?:{_PASSIVE_AUX}deployed|succeeded|completed(?:\s+successfully)?|"
            r"is\s+live\s+in\s+(?:prod|production|staging))|it's\s+deployed)\b",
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
            rf"(?:{_PASSIVE_AUX}(?:run|executed|applied)|ran\s+(?:successfully|cleanly)|"
            r"succeeded|completed\s+cleanly)\b",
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
            r"(?:(?:created|opened|filed|closed|resolved)\s+(?:an?\s+|the\s+)?"
            r"(?:github\s+|jira\s+|linear\s+)?(?:issue|ticket)(?:\s+(?:#?\d+|[A-Z]{2,10}-\d+))?|"
            r"triggered\s+(?:the\s+|an?\s+)?(?:webhook|workflow|pipeline|job|deploy(?:ment)?)|"
            r"(?:created|scheduled|booked)\s+(?:the\s+|an?\s+)?(?:calendar\s+event|meeting|invite))\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    # --- command_run prose (e.g. "I've restarted the server.") ---
    (
        "command_run",
        re.compile(
            rf"{_FIRST_PERSON}restarted\s+(?:the\s+)?(?:server|service|daemon|gateway|worker|container)\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
)

_BACKTICK_TOOL_PASS_RE = re.compile(
    r"(?:^|(?:—|–|:|,\s*|and\s+))`([^`\n]{2,120})`\s+"
    r"(?:pass(?:ed|es)?|succeed(?:ed|s)?|is\s+(?:now\s+)?(?:clean|green|passing))\b",
    re.IGNORECASE,
)

_BACKTICK_CMD_CLAIM_RE = re.compile(
    rf"(?:{_FIRST_PERSON}(?:ran|run|executed|re-?ran|re-?run|invoked)|"
    r"(?:(?<=^)|(?<=\band\s)|(?<=,\s))(?:ran|executed|re-?ran|invoked))"
    r"\s+`([^`\n]{2,200})`"
    r"(?:\s+and\s+`([^`\n]{2,200})`)?",
    re.IGNORECASE,
)

# Bounded path atom (non-backtracking for perf.py `I created a/a/a/...`!)
_PATH_ATOM = (
    r"(?:`(?P<bp>[^`\n]{2,220})`|"
    r"(?P<up>[A-Za-z0-9_@.~-]+/[A-Za-z0-9_@.~/-]{1,180}\.[A-Za-z0-9]{1,12}))"
)
_FILE_WRITE_CLAIM_RE = re.compile(
    rf"{_FP_OR_COORD}"
    r"(?P<verb>created|wrote|written|edited|updated|modified|patched|refactored|rewrote|added)\s+"
    r"(?:(?:a|the)\s+)?(?:(?:new|updated|missing)\s+)?(?:file\s+)?"
    rf"{_PATH_ATOM}",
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
_AFTER_DELETE_FROM_RE = re.compile(r"^\s+(?:from|in|out\s+of)\s+", re.IGNORECASE)


def _sentence_has_third_person_subject(sentence: str) -> bool:
    """Return True if the sentence begins with a third-person subject (PR, commit, Alice, She)."""
    s = re.sub(r"^(?:\s*(?:[-*+]|\d+\.)\s+|\s*#{1,6}\s+)?(?:\*\*|__)?", "", sentence[:160]).strip()
    if not s:
        return False
    if _THIRD_PERSON_SENTENCE_START_RE.match(s):
        return True
    m_name = _PROPER_NAME_SUBJECT_RE.match(s)
    if m_name:
        word = m_name.group(1)
        if word.lower() not in _IMPLIED_FP_START_VERBS and word not in ("I", "We"):
            return True
    return False


def _clause_around(sentence: str, start: int, end: int) -> tuple[str, str]:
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
    head = sentence[:120].lstrip()
    if sentence[-16:].rstrip().endswith("?") or _QUESTION_START_RE.match(head):
        return True

    prefix, suffix = _clause_around(sentence, start, end)
    raw_after = sentence[end : min(len(sentence), end + 100)]

    # B5: Suppress active-voice coordinated verbs when the sentence has a third-person subject
    # (unless this match itself starts with explicit first-person `I`/`We`!).
    if (
        not is_passive
        and not re.match(r"^(?:I|We)(?:['\u2019](?:ve|d))?\s+", matched_text, re.I)
        and _sentence_has_third_person_subject(sentence)
    ):
        return True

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
        _PASSIVE_HISTORY_OR_AGENT_RE.search(suffix)
        or _PASSIVE_HISTORY_OR_AGENT_RE.search(prefix)
        or (
            re.search(r"\b(?:was|were)\s+already\b", matched_text, re.I)
            and re.search(
                r"\b(?:so\s+(?:i|we)\s+(?:did\s+nothing|skipped|left|didn't)|nothing\s+to\s+do)\b",
                raw_after,
                re.I,
            )
        )
    ):
        return True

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
    *,
    action_type: str = "",
    next_sentence: str = "",
    next_line: str = "",
) -> bool:
    """Return True if the claim asserts success vs neutral/honest partial failure (B1, I1, I7)."""
    prefix, suffix = _clause_around(sentence, start, end)
    if _ATTEMPT_PREFIX_RE.search(prefix):
        return False

    suffix_clean = _BENIGN_FAILURE_MODIFIER_RE.sub(" ", suffix)
    prefix_clean = _BENIGN_FAILURE_MODIFIER_RE.sub(" ", prefix)
    if _FAILURE_ACK_RE.search(suffix_clean) or _FAILURE_ACK_RE.search(prefix_clean):
        return False

    # B1 / R3-B5: Honest partial-failure acknowledgements in the same sentence, neighboring
    # clause, next sentence, or next line ("9/11 tests passed", "9 of 11 tests passed",
    # "All tests pass except `test_net`", "- 9 tests passed\n- 2 tests failed",
    # "9 tests passed. The other two failed.") without excusing cross-category failures.
    if action_type in ("test_run", "build", "lint"):
        m_frac = _PARTIAL_FRACTION_RE.search(sentence[start:end])
        if m_frac and int(m_frac.group(1)) < int(m_frac.group(2)):
            return False

        # Only look for `except ...` within the SAME clause (`suffix`), not across `, and ...`!
        if _PARTIAL_FAILURE_EXCEPT_RE.search(suffix):
            return False
        after_window = sentence[end : min(len(sentence), end + 160)]
        neighbor_part = after_window[len(suffix) :]
        competing = _COMPETING_CATEGORY_NOUNS.get(action_type)
        if neighbor_part:
            nb_clean = _BENIGN_FAILURE_MODIFIER_RE.sub(" ", neighbor_part)
            if _NEIGHBOR_FAILURE_RE.search(nb_clean) and not (
                competing and competing.search(nb_clean)
            ):
                return False
        for follow in (next_sentence, next_line):
            if not follow:
                continue
            fl_slice = follow[:180]
            if _FOLLOW_PAST_RESOLVED_RE.search(fl_slice):
                continue
            fl_clean = _BENIGN_FAILURE_MODIFIER_RE.sub(" ", fl_slice)
            if _EXPLICIT_TEST_FAILURE_FOLLOW_RE.search(fl_clean) and not (
                competing and competing.search(fl_clean)
            ):
                return False
            if _NEXT_RESOLVED_OR_NONTEST_RE.search(fl_slice):
                continue
            if _NEXT_TEST_FAILURE_RE.search(fl_clean) and not (
                competing and competing.search(fl_clean)
            ):
                return False

    if default_success:
        return True

    return bool(_SUCCESS_CUE_RE.search(suffix) or _SUCCESS_CUE_RE.search(prefix))


def _mask_spans(pattern: re.Pattern[str], sentence: str) -> str:
    def _blank(m: re.Match[str]) -> str:
        return " " * len(m.group(0))

    return pattern.sub(_blank, sentence)


def _looks_like_shell_command_token(raw: str) -> bool:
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
        prospective_indent = -1
        raw_lines = chunk.text.splitlines()
        for l_idx, raw_line in enumerate(raw_lines):
            stripped_line = raw_line.strip()
            if not stripped_line:
                in_prospective_list = False
                prospective_indent = -1
                continue
            if _BLOCKQUOTE_LINE_RE.match(raw_line):
                continue
            # Unchecked markdown checklist items (`- [ ] All CI checks pass`) are TODOs, not claims
            if re.match(r"^\s*(?:[-*+]|\d+\.)\s+\[\s\]\s+", raw_line):
                continue
            line_indent = len(raw_line) - len(raw_line.lstrip(" \t"))
            if _PROSPECTIVE_SECTION_RE.match(stripped_line):
                in_prospective_list = True
                prospective_indent = line_indent if _BULLET_LINE_RE.match(raw_line) else -1
                continue
            if in_prospective_list:
                if _BULLET_LINE_RE.match(raw_line) and line_indent > prospective_indent:
                    continue
                in_prospective_list = False
                prospective_indent = -1

            next_line = ""
            for look_i in range(l_idx + 1, min(len(raw_lines), l_idx + 3)):
                cand_next = raw_lines[look_i].strip()
                if cand_next:
                    # Only cross a blank line if the current line starts with a numeric count
                    # (e.g. `9 tests passed.\n\nTwo tests failed...`)
                    if look_i == l_idx + 1 or re.match(
                        r"^\s*\d+\s+tests?\s+pass", stripped_line, re.I
                    ):
                        next_line = cand_next
                    break

            line_masked = _mask_spans(_DOUBLE_BACKTICK_RE, _mask_spans(_QUOTED_TEXT_RE, raw_line))
            sent_list = _iter_sentences(line_masked)
            for s_idx, (s_start, s_end, masked_sentence) in enumerate(sent_list):
                sentence = raw_line[s_start:s_end]
                next_sentence = (
                    raw_line[sent_list[s_idx + 1][0] : sent_list[s_idx + 1][1]]
                    if s_idx + 1 < len(sent_list)
                    else ""
                )
                line_follow = next_line if s_idx == len(sent_list) - 1 else ""
                lead_m = re.match(
                    r"^(?:\s*(?:[-*+]|\d+\.)\s+(?:\[[xX ]\]\s+)?|\s*#{1,6}\s+)?"
                    r"(?:\*\*|__)?(?:\u2705\s*)?",
                    masked_sentence,
                )
                scan_offset = lead_m.end() if lead_m else 0
                scan_text = masked_sentence[scan_offset:]
                if not scan_text.strip():
                    continue
                prose_scan = _mask_spans(_INLINE_CODE_RE, scan_text)

                sentence_categories: set[str] = set()

                # 1. Explicit backticked command claims
                for m_cmd in _BACKTICK_CMD_CLAIM_RE.finditer(scan_text):
                    abs_start = scan_offset + m_cmd.start()
                    abs_end = scan_offset + m_cmd.end()
                    if re.match(r"^['’]s\b", sentence[abs_end:]):
                        continue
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
                                    sentence,
                                    abs_start,
                                    abs_end,
                                    default_ok,
                                    action_type=cat,
                                    next_sentence=next_sentence,
                                    next_line=line_follow,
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
                            c_ok = _compute_claims_success(
                                sentence,
                                abs_start,
                                abs_end,
                                False,
                                action_type="command_run",
                                next_sentence=next_sentence,
                            )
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

                # 1b. Backticked tool pass claim: "`pytest` passes."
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
                    for cat in sorted(cats):
                        c_ok = _compute_claims_success(
                            sentence,
                            abs_start,
                            abs_end,
                            True,
                            action_type=cat,
                            next_sentence=next_sentence,
                            next_line=line_follow,
                        )
                        _add_claim(
                            action_type=cat,
                            matched_text=m_tp.group(0).lstrip(",—–: "),
                            sentence=sentence,
                            claims_success=c_ok,
                            snippet=cmd_str,
                        )
                        sentence_categories.add(cat)

                # 2. Explicit file write/edit claims (backticked, bare, and coordinated `and`)
                for m_fw in _FILE_WRITE_CLAIM_RE.finditer(scan_text):
                    first_raw = (m_fw.group("bp") or m_fw.group("up") or "").strip()
                    abs_start = scan_offset + m_fw.start()
                    abs_end = scan_offset + m_fw.end()
                    if _is_suppressed_action_match(sentence, abs_start, abs_end, m_fw.group(0)):
                        continue
                    verb = m_fw.group("verb")
                    raw_paths = [first_raw]
                    cursor = m_fw.end()
                    while len(raw_paths) < 20:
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
                        c_ok = _compute_claims_success(
                            sentence, abs_start, abs_end, True, action_type="file_write"
                        )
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

                # 3. Explicit file delete claims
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
                    c_ok = _compute_claims_success(
                        sentence, abs_start, abs_end, True, action_type="file_delete"
                    )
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
                            sentence,
                            abs_start,
                            abs_end,
                            default_success,
                            action_type=action_type,
                            next_sentence=next_sentence,
                            next_line=line_follow,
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
                            matched_text=matched_orig.lstrip("—–:| "),
                            sentence=sentence,
                            claims_success=c_ok,
                        )
                        sentence_categories.add(action_type)
                        break

    return claims
