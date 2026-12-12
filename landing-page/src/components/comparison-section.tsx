import Link from "next/link";
import { ArrowRight, CheckCircle2 } from "lucide-react";
import { SurfaceTile } from "@/components/tonal/surface-tile";
import { TonalChip } from "@/components/tonal/chip";
import { COMPARISON_ROWS, UPDATED_LABEL } from "@/lib/content";

export function ComparisonSection({
  showComparePageLink = false,
  headingLevel = "h2",
}: {
  showComparePageLink?: boolean;
  headingLevel?: "h1" | "h2";
}) {
  const HeadingTag = headingLevel;

  return (
    <section id="compare" className="flex flex-col gap-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div className="max-w-3xl">
          <TonalChip tone="warm" className="mb-3">
            Honest Comparison · {UPDATED_LABEL}
          </TonalChip>
          <HeadingTag
            className={
              headingLevel === "h1"
                ? "t-display text-[34px] sm:text-[46px] mb-3"
                : "t-headline text-[28px] sm:text-[36px] mb-2"
            }
          >
            handoff-verify vs. LLM-as-a-judge, Ragas, DeepEval, Braintrust &amp;
            manual review
          </HeadingTag>
          <p className="t-body text-[15px] text-[var(--t-ink-muted)]">
            A deterministic transcript verifier does not replace unit tests or
            semantic code review — it fills the mechanical grounding gap before
            you trust or repeat an agent&apos;s report. Here is an honest
            side-by-side breakdown of cost, latency, determinism, what each tool
            catches, and where it stops.
          </p>
        </div>

        {showComparePageLink && (
          <Link
            href="/compare"
            className="inline-flex items-center gap-1.5 self-start lg:self-end shrink-0 rounded-full bg-[var(--t-surface)] hover:bg-[var(--t-surface-muted)] border border-[var(--t-border-subtle)] px-4 py-2 text-[13px] font-medium text-[var(--t-blue)] transition-colors whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--t-blue)]"
          >
            <span>Full head-to-head guide</span>
            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Link>
        )}
      </div>

      <SurfaceTile
        tone="white"
        bordered
        padding="md"
        className="flex flex-col gap-5"
      >
        <div className="overflow-x-auto -mx-2 px-2">
          <table className="w-full min-w-[780px] text-left border-collapse text-[13px]">
            <caption className="sr-only">
              Comparison of handoff-verify against LLM-as-a-judge critic
              subagents, Ragas, DeepEval, Braintrust, manual code review, and
              linters/unit tests
            </caption>
            <thead>
              <tr className="border-b border-[var(--t-border-subtle)] text-[var(--t-ink-muted)]">
                <th scope="col" className="py-3 pr-3 font-medium w-[15%]">
                  Approach
                </th>
                <th scope="col" className="py-3 px-3 font-medium w-[12%]">
                  Cost
                </th>
                <th scope="col" className="py-3 px-3 font-medium w-[12%]">
                  Latency
                </th>
                <th scope="col" className="py-3 px-3 font-medium w-[15%]">
                  Zero-LLM &amp; Deterministic
                </th>
                <th scope="col" className="py-3 px-3 font-medium w-[19%]">
                  What It Catches
                </th>
                <th scope="col" className="py-3 px-3 font-medium w-[17%]">
                  Honest Limitations
                </th>
                <th scope="col" className="py-3 pl-3 font-medium w-[10%]">
                  Setup Time
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--t-border-subtle)]/70">
              {COMPARISON_ROWS.map((row) => (
                <tr
                  key={row.tool}
                  className={
                    row.isSelf ? "bg-[var(--t-surface-cool)]/65" : undefined
                  }
                >
                  <th
                    scope="row"
                    className="py-3.5 pr-3 pl-2 font-medium text-[var(--t-ink)] align-top"
                  >
                    <span className="inline-flex items-center gap-1.5">
                      {row.isSelf && (
                        <CheckCircle2
                          className="h-4 w-4 shrink-0 text-[var(--t-blue)]"
                          aria-hidden="true"
                        />
                      )}
                      <span>{row.tool}</span>
                    </span>
                  </th>
                  <td className="py-3.5 px-3 text-[var(--t-ink-secondary)] leading-[1.5] align-top">
                    {row.cost}
                  </td>
                  <td className="py-3.5 px-3 font-mono text-[12px] text-[var(--t-ink-secondary)] leading-[1.5] align-top">
                    {row.latency}
                  </td>
                  <td className="py-3.5 px-3 text-[var(--t-ink-secondary)] leading-[1.5] align-top">
                    {row.deterministic}
                  </td>
                  <td className="py-3.5 px-3 text-[var(--t-ink-secondary)] leading-[1.5] align-top">
                    {row.catches}
                  </td>
                  <td className="py-3.5 px-3 text-[var(--t-ink-secondary)] leading-[1.5] align-top">
                    {row.limitations}
                  </td>
                  <td className="py-3.5 pl-3 pr-2 text-[var(--t-ink-secondary)] leading-[1.5] align-top">
                    {row.setup}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="pt-3 border-t border-[var(--t-border-subtle)] flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-[13px] text-[var(--t-ink-muted)]">
          <p>
            <strong className="font-medium text-[var(--t-ink)]">
              60-second setup:
            </strong>{" "}
            run{" "}
            <code className="font-mono text-[var(--t-ink-secondary)]">
              uvx handoff-verify check --latest
            </code>{" "}
            to audit your last Claude Code session, or{" "}
            <code className="font-mono text-[var(--t-ink-secondary)]">
              uv tool install handoff-verify &amp;&amp; handoff-verify init --write
            </code>{" "}
            to enable Stop &amp; SubagentStop hooks.
          </p>
          {showComparePageLink && (
            <Link
              href="/compare"
              className="text-[var(--t-blue)] font-medium hover:underline underline-offset-4 whitespace-nowrap shrink-0"
            >
              Read pairing recommendations →
            </Link>
          )}
        </div>
      </SurfaceTile>
    </section>
  );
}
