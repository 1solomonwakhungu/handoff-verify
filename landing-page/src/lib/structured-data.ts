import type { AccordionItemData } from "@/components/tonal/accordion";
import {
  APP_VERSION,
  HARLO_URL,
  PYPI_URL,
  REPO_URL,
  SITE_URL,
  UPDATED_DATE,
} from "@/lib/content";

export function buildSoftwareApplicationSchema(pageUrl: string = SITE_URL) {
  return {
    "@context": "https://schema.org",
    "@type": "SoftwareApplication",
    name: "handoff-verify",
    alternateName: "handoff-verify CLI",
    description:
      "Deterministic, zero-LLM CLI and Claude Code Stop/SubagentStop hook that compares AI agent claims with the transcript, checks path:line pointers, checks verbatim code quotes, audits search/pagination scope receipts, and flags unbacked or failed action-completion claims against Claude Code, Codex CLI, and generic JSONL transcripts.",
    applicationCategory: "DeveloperApplication",
    applicationSubCategory: "AI Agent Transcript Verification",
    operatingSystem: "macOS, Linux, Windows",
    softwareVersion: APP_VERSION,
    dateModified: UPDATED_DATE,
    url: pageUrl,
    downloadUrl: PYPI_URL,
    installUrl: PYPI_URL,
    codeRepository: REPO_URL,
    license: "https://opensource.org/licenses/MIT",
    programmingLanguage: "Python",
    runtimePlatform: "Python 3.11+ (standard library only, zero runtime dependencies)",
    isAccessibleForFree: true,
    offers: {
      "@type": "Offer",
      price: "0",
      priceCurrency: "USD",
    },
    author: {
      "@type": "Person",
      name: "Solomon Wakhungu",
      url: HARLO_URL,
    },
    sameAs: [REPO_URL, PYPI_URL, HARLO_URL],
    featureList: [
      "Verify path:line, path:start-end, and #L10-L20 file pointers against Read offset/limit windows and post-edit line shifts",
      "Check inline and fenced verbatim code quotes against observed reads, edits, searches, and command output",
      "Audit absence and completeness claims ('no other callers', 'not used anywhere', 'reviewed all pages') against search roots, truncation limits, and unread pagination cursors",
      "Flag unbacked action-completion claims ('message was sent', 'all tests passed', 'pushed to origin', 'deployed') when zero matching tool calls ran or every execution failed",
      "Zero LLM calls, deterministic read-only execution, no network requests, no API key required",
      "Claude Code Stop and SubagentStop hooks with stop_hook_active infinite-loop guard",
      "Codex CLI rollout transcript auditing and Generic JSONL schema support",
      "17 stable finding codes with text, Markdown, and JSON schema_version 1.0 outputs",
    ],
  };
}

export function buildFaqPageSchema(items: AccordionItemData[]) {
  return {
    "@context": "https://schema.org",
    "@type": "FAQPage",
    mainEntity: items.map((item) => ({
      "@type": "Question",
      name: item.question,
      acceptedAnswer: {
        "@type": "Answer",
        text: item.answer,
      },
    })),
  };
}

export function serializeJsonLd(data: Record<string, unknown>): string {
  return JSON.stringify(data).replace(/</g, "\\u003c");
}
