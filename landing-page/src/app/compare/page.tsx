import type { Metadata } from "next";
import Link from "next/link";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowUpRight,
  GitBranch,
  Terminal,
} from "lucide-react";
import { BrandMark } from "@/components/brand-mark";
import { CodeBlock } from "@/components/code-block";
import { ComparisonSection } from "@/components/comparison-section";
import { SpecsTableSection } from "@/components/specs-table-section";
import { ThemeToggle } from "@/components/theme-toggle";
import { TonalAccordion } from "@/components/tonal/accordion";
import { TonalChip } from "@/components/tonal/chip";
import { SurfaceTile } from "@/components/tonal/surface-tile";
import {
  COMPARE_FAQ_ITEMS,
  COMPARE_URL,
  COMPARISON_DEEP_DIVES,
  HARLO_URL,
  PYPI_URL,
  REPO_URL,
  SIBLING_TOOLS,
  SITE_URL,
  TONAL_URL,
  UPDATED_LABEL,
} from "@/lib/content";
import {
  buildFaqPageSchema,
  buildSoftwareApplicationSchema,
  serializeJsonLd,
} from "@/lib/structured-data";

export const metadata: Metadata = {
  title: "Compare handoff-verify vs LLM-as-a-Judge, Ragas, DeepEval & Braintrust",
  description:
    "Honest comparison of handoff-verify against LLM-as-a-judge critic subagents, Ragas, DeepEval, Braintrust, manual code review, and unit tests. Cost, latency, zero-LLM determinism, limitations, and 60-second setup.",
  alternates: {
    canonical: "/compare",
  },
  openGraph: {
    type: "website",
    url: COMPARE_URL,
    siteName: "handoff-verify",
    title:
      "Compare handoff-verify vs LLM-as-a-Judge, Ragas, DeepEval & Braintrust",
    description:
      "Side-by-side comparison of deterministic transcript verification ($0, zero LLM calls, 0.7 ms median) vs LLM judges, eval frameworks, manual review, and tests.",
  },
};

export default function ComparePage() {
  const softwareJsonLd = serializeJsonLd(
    buildSoftwareApplicationSchema(SITE_URL)
  );

  return (
    <div className="min-h-screen bg-[var(--t-bg)] text-[var(--t-ink)] flex flex-col transition-colors duration-200">
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: softwareJsonLd }}
      />

      {/* Sticky Header */}
      <header className="sticky top-0 z-40 bg-[var(--t-bg)]/90 backdrop-blur-md border-b border-[var(--t-border-subtle)] transition-colors duration-200">
        <div className="mx-auto max-w-6xl px-5 sm:px-8 h-16 flex items-center justify-between gap-4">
          <Link
            href="/"
            className="flex items-center gap-2.5 text-[16px] font-medium tracking-[-0.02em] text-[var(--t-ink)] shrink-0 rounded-[8px] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--t-blue)]"
          >
            <BrandMark className="h-6 w-6 shrink-0" />
            <span>handoff-verify</span>
          </Link>

          <nav
            aria-label="Compare navigation"
            className="hidden md:flex items-center gap-1"
          >
            <Link
              href="/"
              className="inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-[13.5px] font-medium text-[var(--t-ink-secondary)] hover:text-[var(--t-ink)] hover:bg-[var(--t-surface)] transition-colors whitespace-nowrap"
            >
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Overview</span>
            </Link>
            <a
              href="#compare"
              className="rounded-full px-3.5 py-1.5 text-[13.5px] font-medium text-[var(--t-ink-secondary)] hover:text-[var(--t-ink)] hover:bg-[var(--t-surface)] transition-colors whitespace-nowrap"
            >
              Matrix
            </a>
            <a
              href="#pairing"
              className="rounded-full px-3.5 py-1.5 text-[13.5px] font-medium text-[var(--t-ink-secondary)] hover:text-[var(--t-ink)] hover:bg-[var(--t-surface)] transition-colors whitespace-nowrap"
            >
              Head-to-Head
            </a>
            <a
              href="#specs"
              className="rounded-full px-3.5 py-1.5 text-[13.5px] font-medium text-[var(--t-ink-secondary)] hover:text-[var(--t-ink)] hover:bg-[var(--t-surface)] transition-colors whitespace-nowrap"
            >
              Specs
            </a>
            <a
              href="#faq"
              className="rounded-full px-3.5 py-1.5 text-[13.5px] font-medium text-[var(--t-ink-secondary)] hover:text-[var(--t-ink)] hover:bg-[var(--t-surface)] transition-colors whitespace-nowrap"
            >
              FAQ
            </a>
          </nav>

          <div className="flex items-center gap-2 shrink-0">
            <a
              href={REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 rounded-full bg-[var(--t-surface)] hover:bg-[var(--t-surface-muted)] border border-[var(--t-border-subtle)] px-3.5 h-8 sm:h-9 text-[12.5px] font-medium text-[var(--t-ink)] transition-colors whitespace-nowrap"
            >
              <GitBranch className="h-3.5 w-3.5" aria-hidden="true" />
              <span>GitHub</span>
            </a>
            <ThemeToggle />
          </div>
        </div>
      </header>

      <main className="flex-1 mx-auto w-full max-w-6xl px-5 sm:px-8 pt-10 sm:pt-14 pb-20 flex flex-col gap-16 sm:gap-20">
        {/* Main Comparison Table */}
        <ComparisonSection headingLevel="h1" />

        {/* Head-to-Head Breakdown Cards */}
        <section id="pairing" className="flex flex-col gap-6">
          <div className="max-w-3xl">
            <TonalChip tone="blue" className="mb-3">
              When to Use What · {UPDATED_LABEL}
            </TonalChip>
            <h2 className="t-headline text-[28px] sm:text-[36px] mb-2">
              Head-to-head breakdown &amp; how they pair
            </h2>
            <p className="t-body text-[15px] text-[var(--t-ink-muted)]">
              Every tool below solves a real part of the agent reliability
              stack. Use this guide to decide when{" "}
              <code className="font-mono text-[0.9em]">handoff-verify</code>{" "}
              fits — and when you need a different layer instead.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            {COMPARISON_DEEP_DIVES.map((item) => (
              <SurfaceTile
                key={item.alternative}
                tone="neutral"
                bordered
                padding="md"
                className="flex flex-col gap-4"
              >
                <h3 className="t-headline text-[20px]">{item.alternative}</h3>
                <p className="text-[14.5px] font-medium leading-[1.5] text-[var(--t-ink)]">
                  {item.verdict}
                </p>
                <div className="flex flex-col gap-3 text-[13.5px] leading-[1.55] text-[var(--t-ink-secondary)]">
                  <div>
                    <span className="font-medium text-[var(--t-ink)]">
                      When to use the alternative:{" "}
                    </span>
                    {item.whenToUseAlternative}
                  </div>
                  <div>
                    <span className="font-medium text-[var(--t-ink)]">
                      How they pair:{" "}
                    </span>
                    {item.howTheyPair}
                  </div>
                </div>
              </SurfaceTile>
            ))}
          </div>
        </section>

        {/* Honest Limitations & 60-Second Setup */}
        <section className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
          <SurfaceTile
            tone="sand"
            bordered
            padding="md"
            className="lg:col-span-6 flex flex-col gap-4"
          >
            <div className="flex items-center gap-2.5">
              <div className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-[10px] bg-[var(--t-elevated)] border border-[var(--t-border-subtle)] text-[var(--t-warning)]">
                <AlertTriangle className="h-4 w-4" aria-hidden="true" />
              </div>
              <h2 className="t-headline text-[20px]">
                What handoff-verify intentionally does not do
              </h2>
            </div>
            <ul className="flex flex-col gap-2.5 text-[13.5px] leading-[1.55] text-[var(--t-ink-secondary)]">
              <li>
                <strong className="font-medium text-[var(--t-ink)]">
                  Does not judge code correctness or run tests:
                </strong>{" "}
                it is strictly read-only and never executes repository code,
                linters, or test suites.
              </li>
              <li>
                <strong className="font-medium text-[var(--t-ink)]">
                  Does not replace semantic code review:
                </strong>{" "}
                an agent can read every cited line accurately and still make a
                flawed architectural recommendation.
              </li>
              <li>
                <strong className="font-medium text-[var(--t-ink)]">
                  Arbitrary inline script reads:
                </strong>{" "}
                one-liners like{" "}
                <code className="font-mono text-[0.9em]">
                  python - &lt;&lt;EOF
                </code>{" "}
                slicing files cannot always be mapped back to exact line numbers
                — start with default{" "}
                <code className="font-mono text-[0.9em]">--mode advise</code>{" "}
                before opting into{" "}
                <code className="font-mono text-[0.9em]">--mode block</code>.
              </li>
            </ul>
          </SurfaceTile>

          <SurfaceTile
            tone="cool"
            bordered
            padding="md"
            className="lg:col-span-6 flex flex-col gap-4"
          >
            <div className="flex items-center gap-2.5">
              <div className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-[10px] bg-[var(--t-elevated)] border border-[var(--t-border-subtle)] text-[var(--t-blue)]">
                <Terminal className="h-4 w-4" aria-hidden="true" />
              </div>
              <h2 className="t-headline text-[20px]">60-second setup</h2>
            </div>
            <CodeBlock
              label="Try immediately with uvx or wire Claude Code hooks"
              code={`# Try in any empty folder on a bundled sample\nuvx handoff-verify check --sample\n\n# Audit your newest Claude Code session\nuvx handoff-verify check --latest\n\n# Audit your latest Codex CLI rollout transcript\nls -t ~/.codex/sessions/*/*/*/rollout-*.jsonl | head -1 | xargs -I{} uvx handoff-verify check {} --repo .\n\n# Install globally & wire Stop / SubagentStop hooks\nuv tool install handoff-verify\nhandoff-verify init --write && handoff-verify doctor`}
              copyText="uvx handoff-verify check --sample"
            />
          </SurfaceTile>
        </section>

        {/* Full Specs Table */}
        <SpecsTableSection />

        {/* Comparison FAQ */}
        <section id="faq" className="grid grid-cols-1 lg:grid-cols-12 gap-8">
          <div className="lg:col-span-4 flex flex-col gap-3">
            <TonalChip tone="neutral" className="self-start">
              Comparison FAQ
            </TonalChip>
            <h2 className="t-headline text-[28px] sm:text-[34px]">
              Common comparison questions
            </h2>
            <p className="t-body text-[14.5px] text-[var(--t-ink-muted)]">
              Direct answers on cost, zero-LLM determinism, scope limits, and
              Claude Code / Codex CLI setup.
            </p>
            <div className="pt-2">
              <Link
                href="/"
                className="inline-flex items-center gap-1.5 text-[14px] font-medium text-[var(--t-blue)] hover:underline underline-offset-4"
              >
                <ArrowLeft className="h-4 w-4" aria-hidden="true" />
                <span>Back to interactive demo &amp; benchmarks</span>
              </Link>
            </div>
          </div>

          <div className="lg:col-span-8">
            <TonalAccordion items={COMPARE_FAQ_ITEMS} defaultOpenIndex={0} />
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="border-t border-[var(--t-border-subtle)] mt-auto">
        <div className="mx-auto max-w-6xl px-5 sm:px-8 py-8 flex flex-col sm:flex-row items-center justify-between gap-4 text-[13px] text-[var(--t-ink-muted)]">
          <div className="flex items-center gap-2.5 text-[var(--t-ink)] font-medium">
            <BrandMark className="h-5 w-5" />
            <span>handoff-verify</span>
            <span className="text-[var(--t-ink-muted)] font-normal">
              · MIT License · {UPDATED_LABEL}
            </span>
          </div>

          <div className="flex flex-wrap items-center justify-center gap-5">
            <Link href="/" className="hover:text-[var(--t-ink)] transition-colors">
              Home
            </Link>
            <Link
              href="/privacy"
              className="hover:text-[var(--t-ink)] transition-colors"
            >
              Privacy
            </Link>
            <a
              href={REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-[var(--t-ink)] transition-colors"
            >
              GitHub
            </a>
            <a
              href={PYPI_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-[var(--t-ink)] transition-colors"
            >
              PyPI
            </a>
            {SIBLING_TOOLS.map((tool) => (
              <a
                key={tool.name}
                href={tool.url}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-0.5 hover:text-[var(--t-ink)] transition-colors"
              >
                <span>{tool.name}</span>
                <ArrowUpRight className="h-3 w-3" aria-hidden="true" />
              </a>
            ))}
            <a
              href={HARLO_URL}
              className="hover:text-[var(--t-ink)] transition-colors"
            >
              harlo.dev
            </a>
            <span>
              Built with{" "}
              <a
                href={TONAL_URL}
                className="text-[var(--t-blue)] hover:underline underline-offset-4"
              >
                Tonal
              </a>
            </span>
          </div>
        </div>
      </footer>
    </div>
  );
}
