"""Deterministic extraction of concrete tool-backed action-completion claims.

Detects when an assistant's final handoff asserts that it executed a concrete
tool-backed action (running tests/build/lint, sending a message/email/webhook,
committing/pushing/opening/merging a PR, deploying/publishing, running database
migrations, creating/editing/deleting files, executing a shell command, or
performing an external resource mutation).

False-positive discipline:
- Skips fenced code blocks, Markdown blockquotes, prospective sections
  ("Next steps", "Follow-ups", "TODO", etc.), and quoted text ("...", “...”).
- Suppresses negations, conditionals, hypotheticals, modals, future tense,
  recommendations, questions, user-as-actor statements, and third-person
  descriptive prose about what code/CI/services do.
- Every regex uses bounded/linear patterns (ReDoS-free).
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Sequence

from handoff_verify.models import Claim
from handoff_verify.parsers._common import _safe_shlex_split, _split_shell_segments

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

# Mask double-quoted and curly-quoted spans so quoted speech/docs never trigger prose rules.
_QUOTED_TEXT_RE = re.compile(r'"[^"\n]{1,300}"|\u201c[^\u201d\n]{1,300}\u201d')

# --- Guard Patterns (Negation, Conditional, Modal, Question, Descriptive, Failure) ---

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
    r"opted\s+not\s+to|chose\s+not\s+to|left\s+un(?:pushed|committed|tested|merged|deployed|sent)"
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
    r"\b(?:sent|pushed|committed|opened|created|merged|deployed|ran|executed|applied|"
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
    r"please|consider|recommend(?:ed|ing)?|suggest(?:ed|ing)?|try\s+(?:running|pushing|deploying|sending)|"
    r"next\s+step|todo|to\s+verify|in\s+order\s+to|so\s+that|"
    r"ensure(?:\s+that)?|make\s+sure(?:\s+that)?|verify\s+that|confirm\s+that|check\s+that|"
    r"hypothetically|for\s+example|e\.g\.|for\s+instance|example\s*:|"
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

_USER_OR_SYSTEM_SUBJECT_RE = re.compile(
    r"\b(?:"
    r"you|the\s+user|a\s+user|users|someone|they|the\s+caller|the\s+client|"
    r"the\s+(?:function|method|handler|endpoint|service|worker|script|hook|workflow|"
    r"pipeline|job|test|cli|tool|app|server|agent|assistant|bot|voice\s+assistant|"
    r"webhook|cron|trigger|action|command|module|class|component|library|package|pr|commit)|"
    r"this\s+(?:function|method|handler|endpoint|service|worker|script|hook|workflow|"
    r"pipeline|job|test|cli|tool|app|server|agent|assistant|bot|webhook|pr|commit|change|fix)|"
    r"ci|github\s+actions|vercel|netlify|circleci|jenkins|gitlab\s+ci|dependabot"
    r")\s+(?:has\s+|have\s+|had\s+|just\s+|already\s+|automatically\s+|also\s+)?$",
    re.IGNORECASE,
)

_ZERO_ERRORS_PHRASE_RE = re.compile(
    r"\b(?:0|zero|no|without(?:\s+any)?)\s+(?:errors?|failures?|failing\s+tests?|issues?)\b",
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
_CLAUSE_SPLIT_RE = re.compile(r"(?:;|\s+—\s+|\s+–\s+|\bbut\b|\bhowever\b|\bthough\b|\balthough\b)")

# --- Shell Command Classification (shared with verifier) ---

_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")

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


def _strip_shell_wrappers(tokens: list[str]) -> list[str]:
    """Strip leading env assignments and transparent command wrappers (uv run, npx, sidefx...)."""
    toks = list(tokens)
    for _ in range(8):
        if not toks:
            break
        # Strip leading FOO=bar env assignments
        while toks and _ENV_ASSIGN_RE.match(toks[0]):
            toks.pop(0)
        if not toks:
            break
        base = posixpath.basename(toks[0])

        # `sidefx wrap [flags...] -- <cmd...>` or `uvx sidefx wrap [flags...] -- <cmd...>`
        if base in ("uvx", "pipx") and len(toks) >= 2:
            toks = toks[2:] if base == "pipx" and toks[1] == "run" else toks[1:]
            continue

        if base == "sidefx" and len(toks) >= 2 and toks[1] == "wrap":
            if "--" in toks:
                toks = toks[toks.index("--") + 1 :]
                continue
            break

        # `uv run [--flags] <cmd...>`
        if base == "uv" and len(toks) >= 2 and toks[1] == "run":
            idx = 2
            while idx < len(toks) and toks[idx].startswith("-"):
                if toks[idx] in ("--python", "-p", "--with", "--directory", "--project"):
                    idx += 2
                else:
                    idx += 1
            toks = toks[idx:]
            continue

        # `poetry run`, `pipenv run`, `bundle exec`, `pnpm exec`, `yarn exec`, `bunx`, `npx`
        if base in ("npx", "bunx", "pnpx"):
            idx = 1
            while idx < len(toks) and toks[idx].startswith("-"):
                idx += 1
            toks = toks[idx:]
            continue

        if (
            base in ("poetry", "pipenv", "pdm", "hatch", "rye")
            and len(toks) >= 2
            and toks[1] == "run"
        ):
            toks = toks[2:]
            continue

        if base == "bundle" and len(toks) >= 2 and toks[1] == "exec":
            toks = toks[2:]
            continue

        if base in ("pnpm", "yarn", "npm", "bun") and len(toks) >= 2 and toks[1] == "exec":
            toks = toks[2:]
            continue

        if base in ("sudo", "env", "nohup", "time", "nice", "command"):
            idx = 1
            while idx < len(toks) and (
                toks[idx].startswith("-") or _ENV_ASSIGN_RE.match(toks[idx])
            ):
                if base == "sudo" and toks[idx] in ("-u", "-g", "-p"):
                    idx += 2
                else:
                    idx += 1
            toks = toks[idx:]
            continue

        if base == "timeout" and len(toks) >= 2:
            idx = 1
            while idx < len(toks) and toks[idx].startswith("-"):
                idx += 1
            if idx < len(toks):
                idx += 1  # skip duration argument
            toks = toks[idx:]
            continue

        # `bash -c "..."` / `sh -lc "..."` / `zsh -c "..."`
        if (
            base in ("bash", "sh", "zsh")
            and len(toks) >= 3
            and re.fullmatch(r"-[a-zA-Z]*c", toks[1])
        ):
            inner = _safe_shlex_split(toks[2])
            if inner:
                toks = inner
                continue
        break
    return toks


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


def classify_command_segment(segment: str) -> set[str]:
    """Classify a single shell pipeline segment into zero or more action_types."""
    raw_tokens = _safe_shlex_split(segment)
    tokens = _strip_shell_wrappers(raw_tokens)
    if not tokens:
        return set()

    prog = posixpath.basename(tokens[0]).lower()
    low_args = [t.lower() for t in tokens[1:]]
    joined_low = " ".join([prog] + low_args)
    cats: set[str] = set()

    # Python `-m <module>` unwrapping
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
                cats.add("migration")
            elif mod in ("twine",):
                cats.add("deploy")
            elif mod == "handoff_verify" and "eval" in low_args:
                cats.add("test_run")
        elif any("manage.py" in a for a in low_args):
            if "migrate" in low_args:
                cats.add("migration")
            elif "test" in low_args:
                cats.add("test_run")
        elif any("test" in posixpath.basename(a) and a.endswith(".py") for a in low_args):
            cats.add("test_run")

    # Node / Deno built-in test runner & script invocation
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
    if prog in _DEPLOY_EXECUTABLES:
        skip_deploy = (
            (prog == "twine" and "upload" not in low_args)
            or (prog == "terraform" and not any(a in ("apply", "destroy") for a in low_args))
            or (prog == "pulumi" and "up" not in low_args)
            or (prog == "helm" and not any(a in ("upgrade", "install") for a in low_args))
        )
        if not skip_deploy:
            cats.add("deploy")
    if prog in _MAIL_EXECUTABLES:
        cats.add("message_send")

    if prog == "handoff-verify" and low_args and low_args[0] == "eval":
        cats.add("test_run")

    # Package manager / build tool subcommands
    if prog in ("npm", "pnpm", "yarn", "bun"):
        sub = low_args[0] if low_args else ""
        script = low_args[1] if sub == "run" and len(low_args) >= 2 else sub
        if script in (
            "test",
            "t",
            "test:unit",
            "test:e2e",
            "test:integration",
            "vitest",
            "jest",
        ) or (script.startswith("test:") or script.endswith(":test")):
            cats.add("test_run")
        elif script in ("build", "typecheck", "type-check", "check-types", "tsc", "compile") or (
            script.startswith("build:")
        ):
            cats.add("build")
        elif script in ("lint", "lint:fix", "format", "fmt", "prettier", "check"):
            cats.add("lint")
        elif script in ("deploy", "release", "publish"):
            cats.add("deploy")
        elif "migrate" in script:
            cats.add("migration")

    if prog == "next" and low_args and low_args[0] == "build":
        cats.add("build")

    if prog == "uv":
        sub = low_args[0] if low_args else ""
        if sub == "build":
            cats.add("build")
        elif sub == "publish":
            cats.add("deploy")

    if prog in ("hatch", "poetry", "flit"):
        sub = low_args[0] if low_args else ""
        if sub == "build":
            cats.add("build")
        elif sub == "publish":
            cats.add("deploy")

    if prog == "cargo":
        sub = low_args[0] if low_args else ""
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
        if "test" in low_args:
            cats.add("test_run")
        if any(a in ("build", "compile", "package") for a in low_args):
            cats.add("build")
        if "ecto.migrate" in low_args:
            cats.add("migration")

    # Git operations
    if prog == "git":
        sub = _git_subcommand(tokens)
        if sub == "commit":
            cats.add("git_commit")
        elif sub == "push":
            cats.add("git_push")
        elif sub == "merge":
            cats.add("pr_merge")
        elif sub == "rm":
            cats.add("file_delete")
            cats.add("file_write")
        elif sub in ("mv", "apply"):
            cats.add("file_write")

    # GitHub / GitLab CLIs
    if prog == "gh" and len(low_args) >= 2:
        pair = (low_args[0], low_args[1])
        if pair == ("pr", "create"):
            cats.add("pr_create")
        elif pair == ("pr", "merge"):
            cats.add("pr_merge")
        elif pair in (("pr", "comment"), ("issue", "comment"), ("pr", "review")):
            cats.add("message_send")
            cats.add("external_tool")
        elif pair == ("release", "create"):
            cats.add("deploy")
        elif pair in (
            ("issue", "create"),
            ("issue", "close"),
            ("issue", "edit"),
            ("pr", "close"),
            ("pr", "edit"),
        ):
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

    # Cloud / deploy / container CLIs
    if prog == "docker":
        if "build" in low_args:
            cats.add("build")
        if "push" in low_args:
            cats.add("deploy")
    if prog in ("fly", "flyctl") and "deploy" in low_args:
        cats.add("deploy")
    if prog == "kubectl" and any(a in ("apply", "rollout", "set") for a in low_args):
        cats.add("deploy")
    if prog == "aws":
        if any(a in ("ses", "sns") for a in low_args):
            cats.add("message_send")
        if any(a in ("deploy", "s3", "ecs", "lambda", "eks") for a in low_args):
            cats.add("deploy")
    if prog == "gcloud" and "deploy" in low_args:
        cats.add("deploy")

    # Migration CLIs
    if prog in ("alembic", "flyway", "liquibase", "goose", "golang-migrate"):
        cats.add("migration")
    if prog == "migrate" and any(a in ("up", "down", "-path") for a in low_args):
        cats.add("migration")
    if prog in (
        "prisma",
        "drizzle-kit",
        "knex",
        "typeorm",
        "sequelize",
        "sqlx",
        "diesel",
        "supabase",
    ) and any("migrat" in a or a == "push" for a in low_args):
        cats.add("migration")
    if prog in ("rails", "rake", "django-admin") and any("migrat" in a for a in low_args):
        cats.add("migration")

    # HTTP / webhook / messaging CLIs
    if prog in ("curl", "http", "xh", "wget"):
        is_mutating_http = any(
            a
            in (
                "-x",
                "--request",
                "-d",
                "--data",
                "--data-raw",
                "--data-binary",
                "-f",
                "--form",
                "--json",
                "post",
                "put",
                "patch",
                "delete",
            )
            for a in low_args
        ) or any(
            kw in joined_low
            for kw in (
                "webhook",
                "slack",
                "discord",
                "telegram",
                "sendgrid",
                "twilio",
                "resend",
                "mailgun",
                "notify",
            )
        )
        if is_mutating_http:
            cats.add("message_send")
            cats.add("external_tool")

    # Custom script names (`./scripts/deploy.sh`, `./run_tests.sh`, `./migrate.sh`)
    if prog.endswith((".sh", ".bash", ".zsh", ".py", ".js", ".ts")) or "/" in tokens[0]:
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
    if prog in ("rm", "unlink", "rmdir"):
        cats.add("file_delete")
        cats.add("file_write")

    return cats


def classify_command_string(command: str) -> set[str]:
    """Classify a potentially compound shell command into action_types."""
    if not command or not command.strip():
        return set()
    cats: set[str] = set()
    for comp in _split_shell_segments(command, ("&&", "||", ";", "\n")):
        for pipe_seg in _split_shell_segments(comp, ("|",)):
            cats.update(classify_command_segment(pipe_seg))
    return cats


def extract_command_core_signature(command: str) -> tuple[str, str | None] | None:
    """Return `(executable, subcommand_or_None)` for a single shell command string."""
    for comp in _split_shell_segments(command, ("&&", "||", ";", "\n")):
        pipes = _split_shell_segments(comp, ("|",))
        if not pipes:
            continue
        toks = _strip_shell_wrappers(_safe_shlex_split(pipes[0]))
        if not toks:
            continue
        prog = posixpath.basename(toks[0]).lower()
        if prog == "git":
            return (prog, _git_subcommand(toks))
        sub: str | None = None
        for t in toks[1:]:
            if not t.startswith("-"):
                sub = t.lower()
                break
        return (prog, sub)
    return None


# --- Action Claim Extraction Rules ---

# Each tuple: (action_type, regex, default_claims_success)
# Patterns require past-tense / present-perfect / explicit completion phrasing so
# descriptive present-tense code commentary ("The function sends an email") never matches.

_FIRST_PERSON = r"(?:I|We)\s+(?:have\s+|'ve\s+|just\s+|already\s+|also\s+|successfully\s+){0,2}"
_FP_OR_COORD = rf"(?:{_FIRST_PERSON}|(?<=^)|(?<=\band\s)|(?<=,\s))"
_START_OR_FP = rf"(?:^|(?:[-*+]\s+)|{_FIRST_PERSON})"

_ACTION_PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    # --- test_run ---
    (
        "test_run",
        re.compile(
            r"\b(?:all\s+(?:\d+\s+)?(?:unit\s+|integration\s+|e2e\s+|end-to-end\s+)?"
            r"tests?|the\s+(?:full\s+)?test\s+suite|all\s+test\s+suites?|"
            r"(?:unit|integration|e2e)\s+tests?|"
            r"(?:pytest|jest|vitest|mocha|rspec|cargo\s+test|go\s+test|npm\s+test))\s+"
            r"(?:all\s+)?(?:pass(?:ed|es)?|succeed(?:ed|s)?|are\s+(?:passing|green)|is\s+(?:passing|green))\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "test_run",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"(?:ran|executed|re-?ran)\s+(?:the\s+|all\s+)?(?:full\s+)?"
            r"(?:unit\s+|integration\s+|e2e\s+|end-to-end\s+)?"
            r"(?:tests?|test\s+suite|pytest|jest|vitest|mocha|rspec|cargo\s+test|go\s+test|npm\s+test)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "test_run",
        re.compile(
            r"\b(?:tests?|test\s+suite)\s+(?:were|have\s+been)\s+(?:run|executed)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    # --- build ---
    (
        "build",
        re.compile(
            r"\b(?:the\s+)?(?:build|compilation|typecheck|type[- ]?check(?:ing)?)\s+"
            r"(?:pass(?:ed|es)?|succeed(?:ed|s)?|completed?\s+(?:cleanly|successfully)|"
            r"is\s+(?:clean|green|passing)|finished\s+cleanly)\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "build",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"(?:ran|executed|re-?ran)\s+(?:the\s+)?(?:full\s+)?"
            r"(?:build|typecheck|type[- ]?check(?:er)?)\b",
            re.IGNORECASE,
        ),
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
    ),
    # --- lint ---
    (
        "lint",
        re.compile(
            r"\b(?:the\s+)?(?:lint(?:er|ing)?|formatting\s+check|ruff|eslint|prettier|clippy|flake8|biome)\s+"
            r"(?:pass(?:ed|es)?|succeed(?:ed|s)?|is\s+(?:clean|green|passing)|"
            r"reported\s+(?:no|0|zero)\s+(?:errors?|issues?|warnings?))\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "lint",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"(?:ran|executed|re-?ran)\s+(?:the\s+)?(?:lint(?:er|ing)?|ruff|eslint|prettier|clippy|flake8|biome|formatting\s+checks?)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    # --- git_push ---
    (
        "git_push",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"pushed\s+(?:(?:the\s+|my\s+|our\s+|all\s+)?(?:branch|changes?|commits?|tag|tags|code|updates?|fixes?|work)\s*)?"
            r"(?:to\s+(?:origin|upstream|remote|github|gitlab|main|master|`[^`\n]{1,80}`)|"
            r"up\s+to\s+(?:origin|remote|github))",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "git_push",
        re.compile(
            rf"{_FIRST_PERSON}pushed\s+(?:the\s+|my\s+|our\s+)?(?:branch|changes?|commits?|tag|tags|updates?|fixes?)\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "git_push",
        re.compile(
            r"\b(?:the\s+)?(?:branch|changes?|commits?)\s+(?:was|were|has\s+been|have\s+been)\s+"
            r"pushed(?:\s+to\s+(?:origin|upstream|remote|github|gitlab|main|master|`[^`\n]{1,80}`))?\b",
            re.IGNORECASE,
        ),
        True,
    ),
    # --- git_commit ---
    (
        "git_commit",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"(?:committed\s+(?:the\s+|all\s+|my\s+|our\s+)?(?:changes?|fixes?|updates?|files?|work|everything)|"
            r"created\s+(?:a\s+|the\s+)?(?:git\s+)?commit)\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "git_commit",
        re.compile(
            r"\b(?:the\s+)?(?:changes?|fixes?|updates?)\s+(?:were|have\s+been)\s+committed\b",
            re.IGNORECASE,
        ),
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
    ),
    (
        "pr_create",
        re.compile(
            r"\b(?:a\s+|the\s+)?(?:pr|pull\s+request|mr|merge\s+request)(?:\s+#\d+)?\s+"
            r"(?:was|has\s+been)\s+(?:opened|created|submitted)\b",
            re.IGNORECASE,
        ),
        True,
    ),
    # --- pr_merge ---
    (
        "pr_merge",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"merged\s+(?:the\s+|this\s+)?(?:pr|pull\s+request|mr|merge\s+request|branch)(?:\s+#\d+)?\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "pr_merge",
        re.compile(
            r"\b(?:the\s+)?(?:pr|pull\s+request|mr|merge\s+request)(?:\s+#\d+)?\s+"
            r"(?:was|has\s+been)\s+merged\b",
            re.IGNORECASE,
        ),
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
    ),
    (
        "message_send",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"posted\s+(?:a\s+|the\s+)?(?:message|comment|reply|update|announcement|notification|alert)\s+"
            r"(?:to|on|in)\s+(?:slack|discord|teams|telegram|github|linkedin|x|twitter|the\s+(?:pr|pull\s+request|issue|channel|thread))\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "message_send",
        re.compile(
            r"\b(?:the\s+|your\s+|a\s+)?(?:(?:slack|discord|teams|telegram|whatsapp|email|sms|push)\s+)?"
            r"(?:message|email|e-mail|sms|text\s+message|notification|alert|webhook|reply)\s+"
            r"(?:was|has\s+been)\s+(?:sent|delivered|dispatched|emailed|posted)\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "message_send",
        re.compile(
            r"^\s*(?:message|email|e-mail|sms|notification|alert|webhook)\s+"
            r"(?:sent|delivered|dispatched)(?:\s+successfully|\s+to\b|[.!]|\s*$)",
            re.IGNORECASE,
        ),
        True,
    ),
    # --- deploy ---
    (
        "deploy",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"(?:re-?deployed|deployed(?:\s+(?:the\s+|this\s+)?(?:app|application|service|site|landing\s+page|changes?|build|release|worker|function))?"
            r"(?:\s+to\s+(?:prod|production|staging|preview|vercel|netlify|aws|gcp|fly|cloudflare|kubernetes|k8s|heroku|railway))?|"
            r"published\s+(?:the\s+)?(?:package|release|version|crate|module)(?:\s+to\s+(?:pypi|npm|crates\.io|github))?|"
            r"released\s+v?\d+\.\d+(?:\.\d+)?)\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "deploy",
        re.compile(
            r"\b(?:the\s+)?(?:deployment|deploy|release)\s+"
            r"(?:succeeded|completed(?:\s+successfully)?|was\s+deployed|has\s+been\s+deployed|is\s+live\s+in\s+(?:prod|production|staging))\b",
            re.IGNORECASE,
        ),
        True,
    ),
    # --- migration ---
    (
        "migration",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"(?:ran|executed|applied)\s+(?:the\s+|all\s+)?(?:database\s+|db\s+|schema\s+)?migrations?\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "migration",
        re.compile(
            rf"{_FP_OR_COORD}migrated\s+(?:the\s+)?(?:database|db|schema)\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "migration",
        re.compile(
            r"\b(?:the\s+)?(?:database\s+|db\s+|schema\s+)?migrations?\s+"
            r"(?:were|have\s+been)\s+(?:run|executed|applied)|"
            r"\b(?:database\s+|db\s+|schema\s+)?migrations?\s+(?:succeeded|completed\s+cleanly)\b",
            re.IGNORECASE,
        ),
        True,
    ),
    # --- external_tool ---
    (
        "external_tool",
        re.compile(
            rf"{_FP_OR_COORD}"
            r"(?:(?:created|opened|filed|closed|resolved)\s+(?:a\s+|the\s+)?(?:github\s+|jira\s+|linear\s+)?(?:issue|ticket)(?:\s+#?\d+)?|"
            r"triggered\s+(?:the\s+|a\s+)?(?:webhook|workflow|pipeline|job|deploy(?:ment)?)|"
            r"(?:created|scheduled|booked)\s+(?:the\s+|a\s+)?(?:calendar\s+event|meeting|invite))\b",
            re.IGNORECASE,
        ),
        True,
    ),
)

# Backticked explicit command claim: "I ran `cmd1`" or "I ran `cmd1` and `cmd2`"
_BACKTICK_CMD_CLAIM_RE = re.compile(
    rf"(?:{_FIRST_PERSON}|(?<=^))"
    r"(?:ran|executed|re-?ran|invoked)\s+`([^`\n]{2,200})`"
    r"(?:\s+and\s+`([^`\n]{2,200})`)?",
    re.IGNORECASE,
)

# Explicit file write / create / edit / delete claims targeting a backticked or path token.
_FILE_WRITE_CLAIM_RE = re.compile(
    rf"(?:{_FIRST_PERSON}|(?<=^))"
    r"(?P<verb>created|wrote|edited|updated|modified|patched|refactored|rewrote)\s+"
    r"(?:the\s+(?:file\s+|new\s+file\s+)?)?"
    r"`(?P<path>[^`\n]{2,220})`",
    re.IGNORECASE,
)

_FILE_DELETE_CLAIM_RE = re.compile(
    rf"(?:{_FIRST_PERSON}|(?<=^))"
    r"(?P<verb>deleted|removed|unlinked)\s+"
    r"(?:the\s+(?:file\s+|unused\s+file\s+|old\s+file\s+)?)?"
    r"`(?P<path>[^`\n]{2,220})`",
    re.IGNORECASE,
)

# File-delete false positive guard: "removed `foo` from `bar.py`" or "deleted `old_fn` in `bar.py`"
_AFTER_DELETE_FROM_RE = re.compile(r"^\s+(?:from|in|out\s+of)\s+", re.IGNORECASE)


def _clause_around(sentence: str, start: int, end: int) -> tuple[str, str]:
    """Return `(clause_prefix, clause_suffix)` bounded by local clause delimiters."""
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


def _is_suppressed_action_match(sentence: str, start: int, end: int, matched_text: str) -> bool:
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
        f"{matched_text}{suffix[:30]}"
    ):
        return True
    if _MODAL_OR_HYPOTHETICAL_PREFIX_RE.search(prefix):
        return True
    if _CONDITIONAL_PREFIX_RE.search(prefix):
        return True
    if _USER_OR_SYSTEM_SUBJECT_RE.search(prefix):
        return True

    # Guard bare "deployed" without a clear target or first-person subject
    # (e.g. "the deployed version" used as an adjective!)
    if re.fullmatch(r"deployed", matched_text.strip(), re.IGNORECASE):
        if re.search(
            r"\b(?:the|a|an|this|that|our|your|currently|already)\s+$", prefix, re.IGNORECASE
        ):
            return True
        if re.match(
            r"^\s+(?:version|app|service|site|code|branch|commit|build|bundle|instance|environment|artifact|model)\b",
            suffix,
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
    """Determine whether the action claim asserts success/completion vs neutral/failed attempt."""
    prefix, suffix = _clause_around(sentence, start, end)
    if _ATTEMPT_PREFIX_RE.search(prefix):
        return False

    # Strip "0 errors" / "no errors" / "without failures" before checking failure acknowledgments
    after_clean = _ZERO_ERRORS_PHRASE_RE.sub(" ", sentence[start:])
    prefix_clean = _ZERO_ERRORS_PHRASE_RE.sub(" ", prefix)
    if _FAILURE_ACK_RE.search(after_clean) or _FAILURE_ACK_RE.search(prefix_clean):
        return False

    if default_success:
        return True

    # Neutral execution ("I ran pytest") promoted to success if clause explicitly claims pass/clean
    return bool(_SUCCESS_CUE_RE.search(suffix) or _SUCCESS_CUE_RE.search(prefix))


def _mask_quoted_text(sentence: str) -> str:
    """Replace double/curly-quoted spans with spaces of equal length (preserving indices)."""

    def _blank(m: re.Match[str]) -> str:
        return " " * len(m.group(0))

    return _QUOTED_TEXT_RE.sub(_blank, sentence)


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
    # Reject bare prose phrases that don't start with a command-like token
    if not re.fullmatch(r"[A-Za-z0-9_./:@+-]+", first):
        return False
    # Reject pure filenames like `src/app.py` unless executable script `./run.sh` or has args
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
    # Deduplicate by (action_type, file_path, normalized_cmd) per message;
    # if a later sentence upgrades claims_success from False -> True, upgrade in place.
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

            for _, _, sentence in _iter_sentences(raw_line):
                masked = _mask_quoted_text(sentence)
                # Strip leading bullet and optional bold/italic markers while preserving offsets
                lead_m = re.match(r"^(?:\s*(?:[-*+]|\d+\.)\s+)?(?:\*\*|__)?", masked)
                scan_offset = lead_m.end() if lead_m else 0
                scan_text = masked[scan_offset:]
                if not scan_text.strip():
                    continue

                sentence_categories: set[str] = set()

                # 1. Explicit backticked command claims: "I ran `pytest -v`", "I ran `a` and `b`"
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
                        # Skip read-only grep/find/cat/ls commands
                        # (covered by pointers/scope verifiers)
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

                # 2. Explicit file write/edit claims: "I updated `src/auth.py`",
                #    "Created `src/a.py:1-10`"
                for m_fw in _FILE_WRITE_CLAIM_RE.finditer(scan_text):
                    raw_path = m_fw.group("path").strip()
                    path_part, _, _ = _split_path_and_line_suffix(raw_path)
                    if not _is_valid_file_path(path_part, has_line_spec=False):
                        continue
                    abs_start = scan_offset + m_fw.start()
                    abs_end = scan_offset + m_fw.end()
                    if _is_suppressed_action_match(sentence, abs_start, abs_end, m_fw.group(0)):
                        continue
                    norm_p = normalize_path(path_part, base_dirs=base_dirs)
                    c_ok = _compute_claims_success(sentence, abs_start, abs_end, True)
                    _add_claim(
                        action_type="file_write",
                        matched_text=m_fw.group(0),
                        sentence=sentence,
                        claims_success=c_ok,
                        file_path=norm_p,
                    )
                    sentence_categories.add("file_write")

                # 3. Explicit file delete claims: "I deleted `src/old.py`"
                for m_fd in _FILE_DELETE_CLAIM_RE.finditer(scan_text):
                    raw_path = m_fd.group("path").strip()
                    path_part, _, _ = _split_path_and_line_suffix(raw_path)
                    if not _is_valid_file_path(path_part, has_line_spec=False):
                        continue
                    abs_start = scan_offset + m_fd.start()
                    abs_end = scan_offset + m_fd.end()
                    # Avoid "removed `foo.py` from `config.yaml`"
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

                # 4. Prose action-completion patterns across all structured categories
                for action_type, pattern, default_success in _ACTION_PATTERNS:
                    m = pattern.search(scan_text)
                    if not m:
                        continue
                    abs_start = scan_offset + m.start()
                    abs_end = scan_offset + m.end()
                    if _is_suppressed_action_match(sentence, abs_start, abs_end, m.group(0)):
                        continue
                    c_ok = _compute_claims_success(sentence, abs_start, abs_end, default_success)
                    # If this sentence already emitted a backticked command claim for the SAME
                    # action_type, upgrade its claims_success instead of adding a duplicate claim.
                    if action_type in sentence_categories:
                        for existing in claims:
                            if (
                                existing.action_type == action_type
                                and existing.context == sentence
                                and c_ok
                                and not existing.claims_success
                            ):
                                existing.claims_success = True
                        continue
                    _add_claim(
                        action_type=action_type,
                        matched_text=m.group(0),
                        sentence=sentence,
                        claims_success=c_ok,
                    )
                    sentence_categories.add(action_type)

    return claims
