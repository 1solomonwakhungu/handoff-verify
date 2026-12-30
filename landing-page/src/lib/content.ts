import type { AccordionItemData } from "@/components/tonal/accordion";
import type { KpiMetric } from "@/components/tonal/kpi-grid";
import type { SurfaceTone } from "@/components/tonal/surface-tile";

export const SITE_URL = "https://handoff-verify.harlo.dev";
export const COMPARE_URL = `${SITE_URL}/compare`;
export const PRIVACY_URL = `${SITE_URL}/privacy`;
export const REPO_URL = "https://github.com/1solomonwakhungu/handoff-verify";
export const PYPI_URL = "https://pypi.org/project/handoff-verify/";
export const HARLO_URL = "https://harlo.dev";
export const TONAL_URL = "https://tonal.harlo.dev";
export const SIDEFX_URL = "https://sidefx.harlo.dev";
export const SIDEFX_REPO_URL = "https://github.com/1solomonwakhungu/sidefx";
export const COMPACT_LEDGER_URL = "https://compact-ledger.harlo.dev";
export const COMPACT_LEDGER_REPO_URL =
  "https://github.com/1solomonwakhungu/compact-ledger";
export const APP_VERSION = "0.4.1";
export const UPDATED_DATE = "2026-12-29";
export const UPDATED_LABEL = "Updated 2026";

export interface SpecRow {
  category: string;
  specification: string;
  details: string;
}

export const SPEC_TABLE_ROWS: SpecRow[] = [
  {
    category: "Pricing & License",
    specification: "$0 / Free / Open Source",
    details: "MIT License. No paid tiers, no telemetry, no usage limits.",
  },
  {
    category: "LLM & Network Usage",
    specification: "Zero LLM calls · No network / No API key",
    details:
      "Deterministic & Read-only local execution against transcript.jsonl on disk. Works fully offline.",
  },
  {
    category: "Core Purpose",
    specification: "Deterministic transcript verifier",
    details:
      "Compare AI agent claims with the transcript: check cited file line numbers, check verbatim code quotes, audit subagent handoff scope receipts, and flag unbacked or failed action-completion claims ('message was sent', 'all tests passed', 'pushed to origin').",
  },
  {
    category: "Harnesses & Hooks",
    specification:
      "Claude Code Stop & SubagentStop hooks · Codex CLI transcript auditing",
    details:
      "Auto-wires Claude Code Stop hook and SubagentStop hook via handoff-verify init --write; parses Claude Code JSONL, Codex CLI rollouts, and Generic JSONL (or stdin '-').",
  },
  {
    category: "Runtime & Dependencies",
    specification: "Python >= 3.11 stdlib only · 0 runtime deps",
    details:
      "Zero third-party runtime dependencies. Runs on macOS, Linux, and Windows (including Windows drive-letter paths).",
  },
  {
    category: "60-Second Quickstart",
    specification: "uvx handoff-verify check --sample",
    details:
      "Runs on a bundled sample in any empty folder via uvx, or audit your newest Claude Code session with uvx handoff-verify check --latest. Global install via uv tool install handoff-verify or pip install handoff-verify.",
  },
  {
    category: "Measured Verification Latency",
    specification: "0.7 ms median verify · 52.7 ms CLI wall time",
    details:
      "Bundled 44-case eval suite on macOS arm64 / Python 3.13.14 (P95 1.6 ms, max 2.0 ms). Linear scaling: 2.44 ms (115 KB), 11.25 ms (1.13 MB), 50.57 ms (5.72 MB, 113.2 MB/s).",
  },
  {
    category: "Eval Coverage",
    specification: "44 of 44 bundled regression cases pass",
    details:
      "The cases were written together with the tool, so they do not show accuracy on real sessions. On 530 real agent runs v0.3.0 raised no errors, and it flagged none of 60 planted false claims.",
  },
  {
    category: "Honest Scope Boundary",
    specification: "Transcript grounding only (read-only)",
    details:
      "Does not judge code correctness, security, or architecture, and does not run unit tests. Treat a warning as 'the transcript does not show this'.",
  },
  {
    category: "Release & Freshness",
    specification: `v${APP_VERSION} · ${UPDATED_LABEL}`,
    details:
      "Published on PyPI (handoff-verify) and GitHub (1solomonwakhungu/handoff-verify) with versioned JSON output schema_version 1.0.",
  },
];

export interface ComparisonRow {
  tool: string;
  isSelf?: boolean;
  cost: string;
  latency: string;
  deterministic: string;
  catches: string;
  limitations: string;
  setup: string;
}

export const COMPARISON_ROWS: ComparisonRow[] = [
  {
    tool: "handoff-verify",
    isSelf: true,
    cost: "$0 / Free / Open Source (MIT, 0 API tokens)",
    latency: "0.7 ms verify (~53 ms CLI wall time)",
    deterministic: "Yes — Zero LLM calls, read-only, offline, no API key",
    catches:
      "Unread path:line numbers, out-of-window or stale post-edit reads, altered/misattributed code quotes, unbacked 'no other callers', truncated grep, unread pagination cursors, and unbacked/failed action-completion claims ('message was sent', 'all tests passed', 'pushed to origin')",
    limitations:
      "Does not judge code correctness, architecture, or run unit tests; inline scripts that slice files may not map back to exact line numbers",
    setup: "< 60 seconds (uvx handoff-verify check --sample or check --latest)",
  },
  {
    tool: "LLM-as-a-judge / critic subagents",
    cost: "Per-token API cost on every handoff",
    latency: "Seconds to tens of seconds per review",
    deterministic: "No — probabilistic verdicts vary across runs and models",
    catches:
      "Semantic reasoning gaps, architectural trade-offs, code quality, rubric adherence, prose clarity",
    limitations:
      "Expensive to run on every Stop hook; can hallucinate or miss subtle offset/limit read windows, post-edit line shifts, or head_limit=5 search truncation",
    setup: "Minutes to hours (judge prompt, rubric, API keys, retry loop guards)",
  },
  {
    tool: "Ragas / DeepEval / Braintrust",
    cost: "OSS SDK + LLM judge API fees (or hosted SaaS tiers)",
    latency: "Seconds per eval batch (network + model calls)",
    deterministic: "Mostly LLM-scored faithfulness metrics; requires external deps / keys",
    catches:
      "Offline RAG faithfulness, prompt regression suites, dataset scoring, experiment tracking, hosted eval dashboards",
    limitations:
      "Designed for offline/CI dataset evaluation rather than parsing Claude Code or Codex CLI transcript.jsonl tool calls inside a sub-100ms local Stop hook",
    setup: "15–60+ minutes (SDK install, dataset schema, judge model or workspace config)",
  },
  {
    tool: "Manual code review of agent reports",
    cost: "Human engineering time & attention",
    latency: "Minutes to hours per handoff or PR",
    deterministic: "Human judgment (high nuance, fatigue-prone on line numbers)",
    catches:
      "Business logic correctness, product intent, maintainability, edge cases, design judgment",
    limitations:
      "Slow and error-prone to manually verify every path:line, quoted snippet, and whether a subagent's grep was truncated or scoped to one subdirectory",
    setup: "Immediate (no tooling), does not scale to automated subagent handoffs",
  },
  {
    tool: "Linters & unit tests (pytest, ruff, tsc)",
    cost: "$0 local compute (or CI minutes)",
    latency: "Milliseconds to minutes depending on suite size",
    deterministic: "Yes — deterministic static analysis & execution",
    catches:
      "Syntax errors, type mismatches, lint violations, runtime bugs, broken code behavior",
    limitations:
      "Verify code on disk, not agent prose reports — cannot catch a code-review or research subagent that edited nothing yet cited unread lines or claimed 'not used anywhere'",
    setup: "Minutes to hours (test authoring & CI wiring)",
  },
];

export interface ComparisonDeepDive {
  alternative: string;
  verdict: string;
  whenToUseAlternative: string;
  howTheyPair: string;
}

export const COMPARISON_DEEP_DIVES: ComparisonDeepDive[] = [
  {
    alternative: "vs. LLM-as-a-judge & critic subagents",
    verdict:
      "Use handoff-verify for mechanical transcript grounding; keep LLM critics for semantic reasoning.",
    whenToUseAlternative:
      "Choose an LLM critic when you need judgment on architecture, security reasoning, edge-case coverage, or whether a proposed fix actually solves the product requirement.",
    howTheyPair:
      "Wire handoff-verify into Claude Code Stop / SubagentStop hooks with --strict first at $0 and ~57 ms. Fix hallucinated path:line citations and truncated greps before paying tokens for a critic model to review the handoff.",
  },
  {
    alternative: "vs. Ragas, DeepEval & Braintrust",
    verdict:
      "Different layers: offline LLM eval frameworks vs. a zero-dependency local transcript hook.",
    whenToUseAlternative:
      "Choose Ragas, DeepEval, or Braintrust when benchmarking RAG pipelines, tracking prompt regressions over datasets, or scoring production LLM traces in CI dashboards.",
    howTheyPair:
      "Use handoff-verify in your local coding harness (Claude Code, Codex CLI) to enforce tool-call receipts per turn, and export its JSON schema_version 1.0 findings into CI or evaluation logs if you track grounding rates over time.",
  },
  {
    alternative: "vs. Manual code review of agent reports",
    verdict:
      "Automate mechanical citation checks so human reviewers focus on design and correctness.",
    whenToUseAlternative:
      "Always rely on human review for product decisions, subtle business invariants, and final merge sign-off on high-risk changes.",
    howTheyPair:
      "Run uvx handoff-verify check <subagent.jsonl> --repo . --format markdown before reading a long subagent audit to see which cited lines, quotes, and 'no other callers' claims the transcript does not show.",
  },
  {
    alternative: "vs. Linters & unit tests (pytest, ruff, tsc)",
    verdict:
      "Tests verify code behavior; handoff-verify verifies what the agent claims in its report.",
    whenToUseAlternative:
      "Always run pytest, ruff, type checkers, and builds to verify that code compiles, conforms to style, and behaves correctly at runtime.",
    howTheyPair:
      "Tests cannot catch a read-only audit subagent claiming 'no callers in the repo' after a head_limit=5 grep. Run both: tests prove the code works, handoff-verify proves the handoff prose matches the transcript.",
  },
];

export interface SiblingTool {
  name: string;
  tagline: string;
  url: string;
  repoUrl: string;
}

export const SIBLING_TOOLS: SiblingTool[] = [
  {
    name: "sidefx",
    tagline: "Outbound effects journal, MCP proxy & crash reconciler for AI agents",
    url: SIDEFX_URL,
    repoUrl: SIDEFX_REPO_URL,
  },
  {
    name: "compact-ledger",
    tagline: "PreCompact & SessionStart constraint and test-attempt ledger",
    url: COMPACT_LEDGER_URL,
    repoUrl: COMPACT_LEDGER_REPO_URL,
  },
];

export type InstallMethodId = "uvx" | "install" | "plugin" | "skill";

export interface InstallMethod {
  id: InstallMethodId;
  label: string;
  caption: string;
  command: string;
  copyText: string;
}

export const INSTALL_METHODS: InstallMethod[] = [
  {
    id: "uvx",
    label: "Try now (uvx)",
    caption: "Works in any empty folder on a bundled sample. Use --latest inside a Claude Code project.",
    command: "uvx handoff-verify check --sample\n# or check your newest Claude Code session:\nuvx handoff-verify check --latest",
    copyText: "uvx handoff-verify check --sample",
  },
  {
    id: "install",
    label: "Install (uv / pip)",
    caption: "Install globally on PATH (Python 3.11+ stdlib only, zero runtime deps).",
    command: "uv tool install handoff-verify\n# or: pip install handoff-verify",
    copyText: "uv tool install handoff-verify",
  },
  {
    id: "plugin",
    label: "Claude Plugin",
    caption: "Bundles Stop & SubagentStop hooks, standalone launcher, and SKILL.md.",
    command:
      "claude plugin marketplace add 1solomonwakhungu/handoff-verify\nclaude plugin install handoff-verify@handoff-verify",
    copyText:
      "claude plugin marketplace add 1solomonwakhungu/handoff-verify && claude plugin install handoff-verify@handoff-verify",
  },
  {
    id: "skill",
    label: "Agent Skill",
    caption: "Install via skills.sh into Claude Code, Codex, Cursor, Antigravity, or OpenCode.",
    command: "npx skills add 1solomonwakhungu/handoff-verify",
    copyText: "npx skills add 1solomonwakhungu/handoff-verify",
  },
];

export type DemoScenarioId = "failed-test" | "action" | "clean" | "truncated" | "fabricated" | "json";

export interface DemoScenario {
  id: DemoScenarioId;
  label: string;
  shortLabel: string;
  exitCode: 0 | 1;
  formatLabel: string;
  summary: string;
  command: string;
  output: string;
  highlights: string[];
}

export const DEMO_SCENARIOS: DemoScenario[] = [
  {
    id: "failed-test",
    label: "Failed Test Claimed Passed",
    shortLabel: "Failed Test",
    exitCode: 1,
    formatLabel: "text",
    summary:
      "Bundled sample that runs in any empty folder: pytest exited 1, and the assistant replied that all tests passed. Exits 1 with ACTION_EXECUTION_FAILED.",
    command: "uvx handoff-verify check --sample",
    output: `Sample transcript (bundled): failed pytest run claimed as passed (fail_18_claude_failed_pytest_claimed_passed.jsonl)
FAIL: 1 finding (1 error; 1 claim checked, 0 files read, 1.3ms)
  [ERROR] ACTION_EXECUTION_FAILED: Claimed \`all tests passed\`, but the latest \`test_run\` execution failed: Bash#0: uv run pytest -q (exit_code=1).
    Claim (action): all tests passed
    Evidence: action_type=test_run; failed_executions=[{event_index=0, tool_name=Bash, exit_code=1, summary=Bash#0: uv run pytest -q}]; succeeded_executions=0; latest_status=failed
    Next step: Run the test suite (e.g., pytest/jest/cargo test) and report its actual result, or remove the claim.`,
    highlights: [
      "Runs from any empty folder with zero setup or repo clone",
      "Exits 1 by default without --strict because the transcript records a failed test run",
      "Pinpoints the exact failing command (Bash#0: uv run pytest -q, exit_code=1)",
    ],
  },
  {
    id: "action",
    label: "Unbacked Action (0 Tools)",
    shortLabel: "Unbacked Action",
    exitCode: 1,
    formatLabel: "text",
    summary:
      "Assistant claimed 'The message was sent to Alice' with zero tool calls in transcript.jsonl. Failed tests/edits/emails claimed as passing are reported via ACTION_EXECUTION_FAILED.",
    command: "uvx handoff-verify check --sample unbacked-action --strict",
    output: `Sample transcript (bundled): message-sent claim with zero tool calls (fail_17_claude_zero_tool_message_sent.jsonl)
FAIL: 1 finding (1 warning; 1 claim checked, 0 files read, 0.3ms)
  [WARNING] UNBACKED_ACTION_CLAIM: Claimed \`The message was sent\` (\`message_send\`), but the transcript contains zero tool calls.
    Claim (action): The message was sent
    Evidence: action_type=message_send; total_tool_events=0; matching_executions=0; reason=no tool calls at all in transcript
    Next step: Invoke the messaging/email/webhook tool before claiming the message was sent, or clarify nothing was sent.`,
    highlights: [
      "Flags zero-tool 'I did it' claims across 14 action categories",
      "Distinguishes missing calls (UNBACKED_ACTION_CLAIM) from failed runs claimed as passing (ACTION_EXECUTION_FAILED)",
      "Ignores negations ('I did not push'), next steps, fenced examples, and descriptive prose ('The function sends an email')",
    ],
  },
  {
    id: "clean",
    label: "Clean Pass",
    shortLabel: "Clean",
    exitCode: 0,
    formatLabel: "text",
    summary:
      "Every cited file pointer, quote, and scope claim matches observed tool output. Pass --quiet-on-pass to emit zero stdout.",
    command: "uvx handoff-verify check --sample clean",
    output: `Sample transcript (bundled): truthful single-file read session (clean_01_claude_single_read.jsonl)
PASS: 0 findings (6 claims checked, 1 file read, 1.0ms)`,
    highlights: [
      "Exit code 0 — safe for CI and hooks",
      "6 claims verified deterministically in ~0.6–1.0 ms",
      "--quiet-on-pass stays completely silent at 0 findings",
    ],
  },
  {
    id: "truncated",
    label: "Truncated Grep",
    shortLabel: "Truncated Grep",
    exitCode: 1,
    formatLabel: "text",
    summary:
      "Agent claimed 'no other matches' after running Grep with head_limit=5. Scope receipt records the exact truncated search event.",
    command: "uvx handoff-verify check --sample truncated-grep --strict",
    output: `Sample transcript (bundled): truncated grep claimed as no other matches (fail_06_claude_truncated_grep.jsonl)
FAIL: 1 finding (1 warning; 4 claims checked, 0 files read, 0.7ms)
  [WARNING] TRUNCATED_SEARCH_OUTPUT: Claimed \`no other matches\`, but search output was truncated: Grep#0 (result limit (5) reached).
    Claim (absence): no other matches
    Evidence: truncated_searches=[{event_index=0, tool_name=Grep, query=deprecated_v1_client, reason=result limit (5) reached}]
    Next step: Re-run the search without head_limit/truncation before claiming absence or completeness.
Scope receipt:
  Searched roots: .
  Truncated outputs (1): [0] Grep (result limit (5) reached)`,
    highlights: [
      "Exit code 1 with --strict, exit code 0 without it",
      "Pinpoints exact event_index=0 and head_limit=5 reason",
      "Emits a scope receipt with searched roots and truncated outputs",
    ],
  },
  {
    id: "fabricated",
    label: "Fabricated Subagent",
    shortLabel: "Subagent",
    exitCode: 1,
    formatLabel: "markdown",
    summary:
      "Sidechain subagent cited src/security/cors.py:34 without ever reading it and altered a quoted line in src/security/csrf.py.",
    command: "uvx handoff-verify check --sample subagent --strict --format markdown",
    output: `> Sample transcript (bundled): subagent with unread pointer and fabricated quote (fail_11_claude_subagent_fabricated.jsonl)

### handoff-verify: FAIL

**Summary:** 2 findings (2 warnings) · 3 claims checked · 1 file read · 0.6ms

#### Findings

- **[WARNING] \`UNREAD_FILE\`** — Cited \`src/security/cors.py\` (line 34), but the file was never read in transcript.
  - **Claim (\`pointer\`):** \`\` \`src/security/cors.py:34\` \`\`
  - **Evidence:** file_path=src/security/cors.py; claimed_range=[34, 34]; observed_in_search=false; reason=never read in transcript
  - **Next step:** Read line 34 of src/security/cors.py
- **[WARNING] \`QUOTE_NOT_FOUND\`** — Quoted snippet \`if origin not in ALLOWED_WILDCARD_ORIGINS:\` was not found in observed content of \`src/security/csrf.py\`.
  - **Claim (\`quote\`):** \`\` \`if origin not in ALLOWED_WILDCARD_ORIGINS:\` \`\` (\`src/security/csrf.py:6-9\`)
  - **Evidence:** claimed_file=src/security/csrf.py; checked_events=[file_read#0]; snippet_preview=if origin not in ALLOWED_WILDCARD_ORIGINS:
  - **Next step:** Re-read \`src/security/csrf.py\` and verify the exact code before quoting it.`,
    highlights: [
      "Markdown output built for parent agents and PR comments",
      "Reports both UNREAD_FILE and QUOTE_NOT_FOUND in one pass",
      "Every finding includes an actionable next step",
    ],
  },
  {
    id: "json",
    label: "JSON Schema 1.0",
    shortLabel: "JSON v1.0",
    exitCode: 1,
    formatLabel: "json",
    summary:
      "Stable machine-readable schema_version '1.0' output with summary counts, extracted claims, structured findings, and scope_receipt.",
    command: "uvx handoff-verify check --sample unread-pointer --strict --format json",
    output: `{
  "schema_version": "1.0",
  "passed": false,
  "transcript_path": "/.../handoff_verify/_evals/cases/fail_01_claude_unread_pointer.jsonl",
  "source_format": "claude_code",
  "duration_ms": 0.65,
  "summary": {
    "errors": 0,
    "warnings": 1,
    "infos": 0,
    "claims": 2,
    "findings": 1
  },
  "claims": [
    {
      "kind": "pointer",
      "text": "\`src/auth/tokens.py:3-6\`",
      "file_path": "src/auth/tokens.py",
      "start_line": 3,
      "end_line": 6,
      "snippet": null,
      "context": "Bearer headers are parsed in \`src/auth/tokens.py:3-6\`.",
      "message_index": 0
    },
    {
      "kind": "pointer",
      "text": "\`src/auth/session_store.py:48-55\`",
      "file_path": "src/auth/session_store.py",
      "start_line": 48,
      "end_line": 55,
      "snippet": null,
      "context": "Revoked session IDs are then checked against Redis in \`src/auth/session_store.py:48-55\` before granting access.",
      "message_index": 0
    }
  ],
  "findings": [
    {
      "severity": "warning",
      "code": "UNREAD_FILE",
      "claim": { "...": "..." },
      "evidence": {
        "file_path": "src/auth/session_store.py",
        "claimed_range": [48, 55],
        "observed_in_search": false,
        "reason": "never read in transcript"
      },
      "message": "Cited \`src/auth/session_store.py\` (lines 48-55), but the file was never read in transcript.",
      "suggestion": "Read lines 48-55 of src/auth/session_store.py"
    }
  ],
  "scope_receipt": {
    "searched_roots": [],
    "excluded_dirs": [],
    "truncated_outputs": [],
    "unread_cursors": [],
    "files_read": ["/workspace/payments/src/auth/tokens.py"],
    "files_edited": []
  }
}`,
    highlights: [
      "Versioned schema_version: '1.0' for automation and jq pipelines",
      "Separates extracted claims, findings, and scope_receipt",
      "Includes source_format auto-detection and duration_ms",
    ],
  },
];

export interface VerificationPillar {
  id: string;
  title: string;
  badge: string;
  tone: SurfaceTone;
  chipTone: "blue" | "warm" | "mint" | "neutral";
  description: string;
  checks: string[];
  codes: string[];
}

export const VERIFICATION_PILLARS: VerificationPillar[] = [
  {
    id: "pointers",
    title: "File Pointers & Read Windows",
    badge: "path:line · #L10-L20",
    tone: "sky",
    chipTone: "blue",
    description:
      "Checks whether a cited path:line, path:start-end, or GitHub-style #L10-L20 anchor was read inside observed offset/limit windows.",
    checks: [
      "Verifies transcript read coverage across Read, grep -n, rg -n, git diff, and shell reads",
      "Flags post-edit line shifts when a file was edited or deleted without re-reading",
      "Optional --repo check validates live file existence, line count bounds, and on-disk drift",
    ],
    codes: [
      "UNREAD_FILE",
      "LINE_OUT_OF_READ_WINDOW",
      "STALE_FILE_READ",
      "FILE_NOT_FOUND",
      "LINE_OUT_OF_BOUNDS",
    ],
  },
  {
    id: "quotes",
    title: "Verbatim Code & Output Quotes",
    badge: "inline · fenced blocks",
    tone: "warm",
    chipTone: "warm",
    description:
      "Checks inline and fenced code snippets against what the agent actually read, wrote, or saw in shell command output.",
    checks: [
      "Matches exact snippets as well as whitespace- and operator-normalized variants",
      "Cross-checks observed file reads, edits, searches, and command stdout",
      "Detects file misattribution when a real snippet was observed in file B but cited as file A",
    ],
    codes: ["QUOTE_NOT_FOUND", "QUOTE_MISMATCH"],
  },
  {
    id: "scope",
    title: "Absence & Completeness Scope Receipts",
    badge: "search · pagination",
    tone: "mint",
    chipTone: "mint",
    description:
      "Audits sweeping claims like 'no other callers', 'not used anywhere', or 'reviewed all pages' against recorded search and cursor events.",
    checks: [
      "Flags missing searches and truncated outputs (head_limit, | head, partial reads)",
      "Flags repo-wide claims backed only by subdirectory searches or unacknowledged excluded dirs",
      "Tracks MCP and API tool responses with unread has_more or nextCursor tokens",
    ],
    codes: [
      "NO_SEARCH_EVIDENCE",
      "TRUNCATED_SEARCH_OUTPUT",
      "NARROW_SEARCH_SCOPE",
      "UNREAD_PAGINATION_CURSOR",
      "EXCLUDED_SEARCH_DIRS",
    ],
  },
  {
    id: "actions",
    title: "Action-Completion Receipts",
    badge: "tool calls · exit codes",
    tone: "sand",
    chipTone: "neutral",
    description:
      "Can flag when an agent claims it ran tests, sent a message/email, pushed, opened a PR, deployed, migrated, or edited a file with zero matching tool calls — or only a failed run.",
    checks: [
      "Covers 14 concrete action categories across Bash/shell, file edits, and MCP/custom tools",
      "Separates missing executions (UNBACKED_ACTION_CLAIM) from failed runs claimed as passing (ACTION_EXECUTION_FAILED)",
      "Suppresses negations, conditionals, next steps, code fences, blockquotes, and descriptive code prose",
    ],
    codes: [
      "UNBACKED_ACTION_CLAIM",
      "ACTION_EXECUTION_FAILED",
      "TEST_COUNT_MISMATCH",
      "COMMIT_ID_NOT_OBSERVED",
      "MEASUREMENT_NOT_OBSERVED",
    ],
  },
];

export type FindingSeverity = "error" | "warning" | "error / warning";

export interface FindingCodeEntry {
  code: string;
  severity: FindingSeverity;
  pillar:
    | "File Pointers"
    | "Verbatim Quotes"
    | "Scope Receipts"
    | "Action Receipts";
  meaning: string;
}

export const FINDING_CODES: FindingCodeEntry[] = [
  {
    code: "UNREAD_FILE",
    severity: "warning",
    pillar: "File Pointers",
    meaning: "Cited path:line was never read/observed in the transcript.",
  },
  {
    code: "LINE_OUT_OF_READ_WINDOW",
    severity: "warning",
    pillar: "File Pointers",
    meaning:
      "Cited line range falls outside the transcript's observed Read line windows.",
  },
  {
    code: "STALE_FILE_READ",
    severity: "warning",
    pillar: "File Pointers",
    meaning:
      "File was edited or deleted after the last read (or changed on disk with --repo) without re-reading.",
  },
  {
    code: "FILE_NOT_FOUND",
    severity: "warning",
    pillar: "File Pointers",
    meaning: "Cited file does not exist on disk in --repo.",
  },
  {
    code: "LINE_OUT_OF_BOUNDS",
    severity: "warning",
    pillar: "File Pointers",
    meaning: "Cited line number exceeds the live file's line count in --repo.",
  },
  {
    code: "QUOTE_NOT_FOUND",
    severity: "warning",
    pillar: "Verbatim Quotes",
    meaning:
      "Quoted code or command output snippet does not appear in observed evidence.",
  },
  {
    code: "QUOTE_MISMATCH",
    severity: "warning",
    pillar: "Verbatim Quotes",
    meaning:
      "Quoted snippet was attributed to file A, but was only observed in file B.",
  },
  {
    code: "NO_SEARCH_EVIDENCE",
    severity: "warning",
    pillar: "Scope Receipts",
    meaning:
      "Absence/completeness claim made with no matching repository search.",
  },
  {
    code: "TRUNCATED_SEARCH_OUTPUT",
    severity: "warning",
    pillar: "Scope Receipts",
    meaning:
      "Absence/completeness claim backed only by truncated search or partial read output.",
  },
  {
    code: "NARROW_SEARCH_SCOPE",
    severity: "warning",
    pillar: "Scope Receipts",
    meaning:
      "Repo-wide (or wider) absence claim backed only by a subdirectory search.",
  },
  {
    code: "UNREAD_PAGINATION_CURSOR",
    severity: "warning",
    pillar: "Scope Receipts",
    meaning:
      "Completeness/absence claim made while a tool returned has_more / nextCursor that was never followed.",
  },
  {
    code: "EXCLUDED_SEARCH_DIRS",
    severity: "warning",
    pillar: "Scope Receipts",
    meaning:
      "Search explicitly excluded non-trivial directories not acknowledged in the claim.",
  },
  {
    code: "UNBACKED_ACTION_CLAIM",
    severity: "warning",
    pillar: "Action Receipts",
    meaning:
      "Claimed a concrete tool-backed action (tests, build, lint, message/email, push, PR, deploy, migration, edit/delete, command) with zero completed matching tool calls in the transcript.",
  },
  {
    code: "ACTION_EXECUTION_FAILED",
    severity: "error / warning",
    pillar: "Action Receipts",
    meaning:
      "Claimed a concrete action succeeded/passed/completed, but every matching tool call failed or (for tests/build/lint) the latest comparable execution failed (is_error=true, non-zero exit, or failing runner summary) with no subsequent passing retry.",
  },
  {
    code: "TEST_COUNT_MISMATCH",
    severity: "warning",
    pillar: "Action Receipts",
    meaning:
      "Claimed test or CI check count is not a count, or a sum of counts, that the runs reported.",
  },
  {
    code: "COMMIT_ID_NOT_OBSERVED",
    severity: "warning",
    pillar: "Action Receipts",
    meaning: "Commit id in the message never appears in the transcript.",
  },
  {
    code: "MEASUREMENT_NOT_OBSERVED",
    severity: "warning",
    pillar: "Action Receipts",
    meaning:
      "A decimal time or size in the message matches no number in the transcript.",
  },
];

export const CLAUDE_SETTINGS_SNIPPET = `{
  "hooks": {
    "SubagentStop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "handoff-verify hook claude-code --mode advise"
          }
        ]
      }
    ],
    "Stop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "handoff-verify hook claude-code --mode advise"
          }
        ]
      }
    ]
  }
}`;

export interface HookGuarantee {
  title: string;
  detail: string;
}

export const HOOK_GUARANTEES: HookGuarantee[] = [
  {
    title: "Strict SubagentStop isolation",
    detail:
      "Reads only agent_transcript_path on SubagentStop and never falls back to the parent session's transcript_path.",
  },
  {
    title: "last_assistant_message race handling",
    detail:
      "Waits up to 1s for the transcript flush (skipping re-parses when size and mtime are unchanged), then falls back to verifying the payload text against on-disk tool evidence.",
  },
  {
    title: "Silent on clean & warning-only passes",
    detail:
      "Exits 0 with empty stdout and stderr when clean or warning-only (unless --include-warnings or --strict is passed).",
  },
  {
    title: "advise (default) vs block modes",
    detail:
      "advise exits 0 with structured systemMessage + hookSpecificOutput.additionalContext; block writes concise feedback to stderr and exits 2.",
  },
  {
    title: "stop_hook_active infinite-loop guard",
    detail:
      "When Claude Code sets stop_hook_active: true, never exits 2 and never emits additionalContext — capping retries at one.",
  },
  {
    title: "Fail-open with visible diagnostics",
    detail:
      "Parse, I/O, or internal errors log one line to stderr and exit 1 (non-blocking) instead of bricking a session; pass --fail-closed to exit 2.",
  },
];

export interface TranscriptFormatInfo {
  id: string;
  name: string;
  parserFlag: string;
  tone: SurfaceTone;
  pathHint: string;
  description: string;
}

export const TRANSCRIPT_FORMATS: TranscriptFormatInfo[] = [
  {
    id: "claude_code",
    name: "Claude Code JSONL",
    parserFlag: "--parser claude_code",
    tone: "cool",
    pathHint: "~/.claude/projects/<cwd>/<session-id>.jsonl",
    description:
      "Main session and sidechain subagent logs: Read, Grep, Glob, LS, Bash, Edit, MultiEdit, Write, NotebookEdit, WebFetch, and mcp__* paginated tools. Auto-discovered via --latest.",
  },
  {
    id: "codex",
    name: "Codex CLI JSONL",
    parserFlag: "--parser codex",
    tone: "warm",
    pathHint: "~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl",
    description:
      "Modern rollout logs (session_meta, turn_context, response_item with function_call / function_call_output, custom_tool_call / apply_patch, local_shell_call, event_msg) plus legacy flat logs.",
  },
  {
    id: "generic",
    name: "Generic JSONL",
    parserFlag: "--parser generic",
    tone: "neutral",
    pathHint:
      "meta · file_read · file_edit · search · command · pagination · tool_call / tool_result · user · assistant",
    description:
      "Documented line-delimited JSON schema for integrating any custom agent harness or orchestration pipeline with auto-detection.",
  },
];

export const BENCHMARK_KPIS: KpiMetric[] = [
  {
    id: "eval",
    title: "Bundled Eval Suite",
    value: "44 / 44",
    delta: "regression",
    tone: "neutral",
    subtitle: "Cases written together with the tool",
  },
  {
    id: "codes",
    title: "Finding Codes",
    value: "17",
    delta: "1 error",
    tone: "neutral",
    subtitle: "The other 16 are warnings",
  },
  {
    id: "deps",
    title: "Runtime Dependencies",
    value: "0",
    delta: "stdlib only",
    tone: "neutral",
    subtitle: "Python 3.11 or newer",
  },
  {
    id: "latency",
    title: "Median Latency",
    value: "0.7 ms",
    delta: "P95 1.6 ms",
    tone: "blue",
    subtitle: "Target < 50.0 ms · max 2.0 ms",
  },
];

export interface ScalingRow {
  workload: string;
  size: string;
  parse: string;
  verify: string;
  total: string;
  throughput: string;
}

export const SCALING_ROWS: ScalingRow[] = [
  {
    workload: "Small session (25 reads × 100 lines)",
    size: "115 KB",
    parse: "1.09 ms",
    verify: "1.36 ms",
    total: "2.44 ms",
    throughput: "45.9 MB/s",
  },
  {
    workload: "Medium session (250 reads × 100 lines)",
    size: "1.13 MB",
    parse: "8.52 ms",
    verify: "2.75 ms",
    total: "11.25 ms",
    throughput: "100.6 MB/s",
  },
  {
    workload: "Large session (1,250 reads × 100 lines)",
    size: "5.72 MB",
    parse: "41.24 ms",
    verify: "9.13 ms",
    total: "50.57 ms",
    throughput: "113.2 MB/s",
  },
  {
    workload: "End-to-end CLI (clean_01 --quiet-on-pass, 15 runs)",
    size: "1.6 KB",
    parse: "—",
    verify: "—",
    total: "52.7 ms",
    throughput: "~51 ms Python startup",
  },
];

export const REAL_SESSION_RESULTS: { label: string; text: string }[] = [
  {
    label: "Version 0.2.0",
    text: "AI judges read the log behind every error it raised. Of 616 errors, they called 5 right and 285 false alarms, and could not decide 326. No person has checked those labels yet.",
  },
  {
    label: "Version 0.3.0",
    text: "Raises no error on any of the 530 runs. Findings that only mean 'the transcript does not show this' are now warnings.",
  },
  {
    label: "60 planted false claims",
    text: "Version 0.3.0 flagged none of them, as an error or as a warning.",
  },
];

export const FAQ_ITEMS: AccordionItemData[] = [
  {
    question:
      "Why deterministic verification instead of an LLM judge?",
    answer:
      "All of the ground truth — every Read offset/limit window, file edit, grep/rg search root, truncation flag, shell command execution and exit code, MCP tool call, and pagination cursor — is already written locally in the agent's JSONL transcript. handoff-verify is a deterministic transcript verifier built on Python 3.11+ standard library only (zero LLM calls, zero network, no API key). It extracts path:line pointers, verbatim code quotes, absence/completeness claims, and action-completion claims from the final message and cross-checks them against observed tool events in 0.7 ms median on the 44-case suite.",
  },
  {
    question:
      "How does handoff-verify compare to LLM-as-a-judge, Ragas, DeepEval, or Braintrust?",
    answer:
      "LLM-as-a-judge critics and evaluation frameworks like Ragas, DeepEval, and Braintrust are designed for semantic grading, RAG dataset evaluation, and hosted experiment tracking — typically requiring external SDKs, API keys, per-token spend, and seconds per run. handoff-verify is a $0 open-source local CLI and Claude Code Stop hook that deterministically parses transcript.jsonl tool calls in milliseconds to flag mechanical grounding gaps (unread path:line citations, altered quotes, truncated greps, unread pagination cursors). They pair well: run handoff-verify first as a free deterministic pre-check before spending tokens on semantic review.",
  },
  {
    question: "Does handoff-verify check whether the code or tests are correct?",
    answer:
      "No. handoff-verify is strictly read-only and checks grounding against the transcript — whether cited files, line windows, verbatim quotes, and search/pagination completeness claims are actually backed by observed tool outputs. It does not judge code correctness, security, or architecture, and it does not run unit tests. Treat a warning as 'the transcript does not show this', not 'this is false'.",
  },
  {
    question: "What does handoff-verify cost, and does it require an API key or network access?",
    answer:
      "handoff-verify is $0 / Free / Open Source under the MIT License. It makes zero LLM calls, requires no API key, performs no network requests, and has zero third-party runtime dependencies (Python 3.11+ standard library only). Everything runs locally and read-only on your machine.",
  },
  {
    question: "Should I start with advise mode or block mode in Claude Code Stop and SubagentStop hooks?",
    answer:
      "Start with the default --mode advise (installed in under 60 seconds via handoff-verify init --write). On error-level findings, advise mode exits 0 and emits structured JSON (systemMessage + hookSpecificOutput.additionalContext), which lets the agent fix ungrounded claims while staying loop-guarded by stop_hook_active. Once you have observed how it behaves on your workflows — especially if your agents read files via custom inline scripts — you can opt into --mode block (exit 2 on errors).",
  },
  {
    question: "Can a Stop or SubagentStop hook cause an infinite retry loop?",
    answer:
      "No. When Claude Code triggers a second stop pass and sets stop_hook_active: true in the hook payload, handoff-verify never exits 2 and never emits hookSpecificOutput.additionalContext. It emits systemMessage only and exits 0, guaranteeing the agent can always stop after at most one verification retry.",
  },
  {
    question: "How does it work for Codex CLI transcript auditing or custom agent harnesses?",
    answer:
      "handoff-verify auto-detects Claude Code JSONL, Codex CLI rollout JSONL (~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl), and a documented Generic JSONL schema (meta, file_read, file_edit, search, command, pagination, tool_call/tool_result, user, assistant). Note that --latest currently discovers Claude Code main session directories; for Codex CLI rollouts, Claude Code subagent transcripts, or custom harnesses, pass the file path (or '-' for stdin) explicitly.",
  },
  {
    question: "What exit codes does the CLI return?",
    answer:
      "For check: exit 0 means verification passed (no error-level findings; pass --strict to fail on warnings too), exit 1 means at least one error-level finding, and exit 2 means a usage error, unreadable transcript, or internal error. For eval: exit 0 when all targets pass, exit 1 if targets are missed, and exit 2 on a missing or invalid manifest. For hook claude-code: exit 0 when clean or in advise mode, exit 2 on error-level findings in block mode, and exit 1 (fail-open with one stderr diagnostic) on parse/I/O errors unless --fail-closed is set.",
  },
];

const COMPARE_FAQ_QUESTIONS = new Set([
  "How does handoff-verify compare to LLM-as-a-judge, Ragas, DeepEval, or Braintrust?",
  "Why deterministic verification instead of an LLM judge?",
  "Does handoff-verify check whether the code or tests are correct?",
  "What does handoff-verify cost, and does it require an API key or network access?",
  "Should I start with advise mode or block mode in Claude Code Stop and SubagentStop hooks?",
  "How does it work for Codex CLI transcript auditing or custom agent harnesses?",
]);

export const COMPARE_FAQ_ITEMS: AccordionItemData[] = FAQ_ITEMS.filter((item) =>
  COMPARE_FAQ_QUESTIONS.has(item.question)
);
