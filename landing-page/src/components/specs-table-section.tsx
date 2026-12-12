import { SurfaceTile } from "@/components/tonal/surface-tile";
import { TonalChip } from "@/components/tonal/chip";
import {
  APP_VERSION,
  SPEC_TABLE_ROWS,
  UPDATED_LABEL,
} from "@/lib/content";

export function SpecsTableSection() {
  return (
    <section id="specs" className="flex flex-col gap-6">
      <div className="max-w-3xl">
        <TonalChip tone="blue" className="mb-3">
          Specifications, Constraints &amp; Pricing · {UPDATED_LABEL}
        </TonalChip>
        <h2 className="t-headline text-[28px] sm:text-[36px] mb-2">
          Deterministic transcript verifier — specs &amp; $0 open-source pricing
        </h2>
        <p className="t-body text-[15px] text-[var(--t-ink-muted)]">
          Built to verify AI agent claims, catch hallucinated file line numbers,
          run as a Claude Code Stop hook or SubagentStop hook, and audit
          subagent handoff reports and Codex CLI transcripts locally with zero
          LLM calls, no network access, and no API key.
        </p>
      </div>

      <SurfaceTile tone="white" bordered padding="md" className="flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="t-headline text-[20px]">
            Technical specification &amp; pricing summary
          </h3>
          <div className="flex flex-wrap items-center gap-2">
            <TonalChip tone="mint" className="font-mono text-[11px]">
              $0 / Free / Open Source
            </TonalChip>
            <TonalChip tone="neutral" className="font-mono text-[11px]">
              v{APP_VERSION} · {UPDATED_LABEL}
            </TonalChip>
          </div>
        </div>

        <div className="overflow-x-auto -mx-2 px-2">
          <table className="w-full text-left border-collapse text-[13.5px]">
            <caption className="sr-only">
              handoff-verify technical specifications, constraints, supported
              harnesses, and pricing ({UPDATED_LABEL})
            </caption>
            <thead>
              <tr className="border-b border-[var(--t-border-subtle)] text-[var(--t-ink-muted)]">
                <th
                  scope="col"
                  className="py-3 pr-4 font-medium whitespace-nowrap w-[22%]"
                >
                  Category
                </th>
                <th
                  scope="col"
                  className="py-3 px-4 font-medium whitespace-nowrap w-[30%]"
                >
                  Specification
                </th>
                <th scope="col" className="py-3 pl-4 font-medium">
                  Verified Details
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--t-border-subtle)]/70">
              {SPEC_TABLE_ROWS.map((row) => (
                <tr key={row.category}>
                  <th
                    scope="row"
                    className="py-3.5 pr-4 font-medium text-[var(--t-ink)] align-top whitespace-nowrap"
                  >
                    {row.category}
                  </th>
                  <td className="py-3.5 px-4 font-medium text-[var(--t-ink)] align-top">
                    {row.specification}
                  </td>
                  <td className="py-3.5 pl-4 text-[var(--t-ink-secondary)] leading-[1.55] align-top">
                    {row.details}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SurfaceTile>
    </section>
  );
}
