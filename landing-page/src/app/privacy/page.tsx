import type { Metadata } from "next";
import Link from "next/link";
import { ArrowLeft, ArrowUpRight, GitBranch } from "lucide-react";
import { BrandMark } from "@/components/brand-mark";
import { ThemeToggle } from "@/components/theme-toggle";
import { TonalChip } from "@/components/tonal/chip";
import { SurfaceTile } from "@/components/tonal/surface-tile";
import {
  HARLO_URL,
  PRIVACY_URL,
  PYPI_URL,
  REPO_URL,
  SIBLING_TOOLS,
  TONAL_URL,
  UPDATED_LABEL,
} from "@/lib/content";

export const metadata: Metadata = {
  title: "Privacy",
  description:
    "Plain facts about what the handoff-verify CLI, Claude Code plugin, and website read, write, and collect.",
  alternates: {
    canonical: "/privacy",
  },
  openGraph: {
    type: "website",
    url: PRIVACY_URL,
    siteName: "handoff-verify",
    title: "Privacy - handoff-verify",
    description:
      "What handoff-verify reads on your computer, why nothing is sent or stored, and what this website uses.",
  },
};

const ISSUES_URL = `${REPO_URL}/issues`;
const SECURITY_ADVISORY_URL = `${REPO_URL}/security/advisories/new`;

export default function PrivacyPage() {
  return (
    <div className="min-h-screen bg-[var(--t-bg)] text-[var(--t-ink)] flex flex-col transition-colors duration-200">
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
            aria-label="Privacy navigation"
            className="hidden md:flex items-center gap-1"
          >
            <Link
              href="/"
              className="inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-[13.5px] font-medium text-[var(--t-ink-secondary)] hover:text-[var(--t-ink)] hover:bg-[var(--t-surface)] transition-colors whitespace-nowrap"
            >
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Overview</span>
            </Link>
            <Link
              href="/compare"
              className="rounded-full px-3.5 py-1.5 text-[13.5px] font-medium text-[var(--t-ink-secondary)] hover:text-[var(--t-ink)] hover:bg-[var(--t-surface)] transition-colors whitespace-nowrap"
            >
              Compare
            </Link>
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

      <main className="flex-1 mx-auto w-full max-w-3xl px-5 sm:px-8 pt-10 sm:pt-14 pb-20 flex flex-col gap-8">
        <div className="flex flex-col gap-3">
          <TonalChip tone="neutral" className="self-start">
            Privacy · Updated December 30, 2026
          </TonalChip>
          <h1 className="t-headline text-[30px] sm:text-[40px] leading-[1.12]">
            What handoff-verify reads, writes, and sends
          </h1>
          <p className="t-body text-[15.5px] text-[var(--t-ink-secondary)] leading-[1.6]">
            <code className="font-mono text-[0.9em]">handoff-verify</code> is a
            local Python command-line tool and Claude Code plugin for software
            developers. Everything it checks runs on your own computer.
          </p>
        </div>

        <SurfaceTile
          tone="neutral"
          bordered
          padding="md"
          className="flex flex-col gap-3"
        >
          <h2 className="t-headline text-[20px]">What the tool reads</h2>
          <p className="text-[14.5px] leading-[1.65] text-[var(--t-ink-secondary)]">
            When you run{" "}
            <code className="font-mono text-[0.9em]">handoff-verify</code> or
            when Claude Code runs its{" "}
            <code className="font-mono text-[0.9em]">Stop</code> or{" "}
            <code className="font-mono text-[0.9em]">SubagentStop</code> hook,
            the tool reads that session&apos;s log file on your computer. The
            log holds whatever was typed, read, or printed in the session, so it
            can contain personal data. The tool also opens project files that
            the reply cites so it can check line numbers and quoted snippets.
          </p>
          <p className="text-[14.5px] leading-[1.65] text-[var(--t-ink-secondary)]">
            It uses this input only to check the reply. If it finds a problem,
            it prints a short report in the session that can quote the reply,
            file paths, and commands. Common forms of passwords, tokens, and API
            keys in commands are masked, though masking cannot catch every form.
          </p>
        </SurfaceTile>

        <SurfaceTile
          tone="neutral"
          bordered
          padding="md"
          className="flex flex-col gap-3"
        >
          <h2 className="t-headline text-[20px]">
            The tool sends and stores nothing
          </h2>
          <p className="text-[14.5px] leading-[1.65] text-[var(--t-ink-secondary)]">
            The CLI and plugin have no connectors, make no network calls, and
            include no telemetry. Each check runs in memory and ends when the
            check ends. When triggered by a Claude Code hook, the report is
            added to the current Claude Code session log, which Claude Code
            manages. Claude sees the report like any other text in that session.
          </p>
          <p className="text-[14.5px] leading-[1.65] text-[var(--t-ink-secondary)]">
            <code className="font-mono text-[0.9em]">handoff-verify</code> is
            built for software developers and is not intended for people under
            18.
          </p>
        </SurfaceTile>

        <SurfaceTile
          tone="neutral"
          bordered
          padding="md"
          className="flex flex-col gap-3"
        >
          <h2 className="t-headline text-[20px]">Files the tool can write</h2>
          <p className="text-[14.5px] leading-[1.65] text-[var(--t-ink-secondary)]">
            Two kinds of files can be written on your computer, neither with
            session content:
          </p>
          <ul className="list-disc pl-5 flex flex-col gap-2 text-[14.5px] leading-[1.65] text-[var(--t-ink-secondary)]">
            <li>
              Python&apos;s own bytecode cache files (
              <code className="font-mono text-[0.9em]">__pycache__</code>) in
              the package or plugin folder when Python runs the tool.
            </li>
            <li>
              Hook entries in a Claude Code settings file, only when you run{" "}
              <code className="font-mono text-[0.9em]">
                handoff-verify init --write
              </code>
              .
            </li>
          </ul>
        </SurfaceTile>

        <SurfaceTile
          tone="neutral"
          bordered
          padding="md"
          className="flex flex-col gap-3"
        >
          <h2 className="t-headline text-[20px]">This website</h2>
          <p className="text-[14.5px] leading-[1.65] text-[var(--t-ink-secondary)]">
            <code className="font-mono text-[0.9em]">
              handoff-verify.harlo.dev
            </code>{" "}
            is a static documentation site. It runs no analytics scripts, sets
            no tracking cookies, and collects no form submissions.
          </p>
          <ul className="list-disc pl-5 flex flex-col gap-2 text-[14.5px] leading-[1.65] text-[var(--t-ink-secondary)]">
            <li>
              The theme toggle saves one key (
              <code className="font-mono text-[0.9em]">
                handoff-verify-theme
              </code>
              ) in your browser&apos;s{" "}
              <code className="font-mono text-[0.9em]">localStorage</code> so
              light or dark mode stays set across visits.
            </li>
            <li>
              Pages request the Google Sans font from{" "}
              <code className="font-mono text-[0.9em]">
                fonts.googleapis.com
              </code>{" "}
              and{" "}
              <code className="font-mono text-[0.9em]">fonts.gstatic.com</code>
              .
            </li>
            <li>
              The site is hosted on Vercel, which receives standard HTTP request
              data (such as IP address and user agent) when serving pages.
            </li>
          </ul>
        </SurfaceTile>

        <SurfaceTile
          tone="neutral"
          bordered
          padding="md"
          className="flex flex-col gap-3"
        >
          <h2 className="t-headline text-[20px]">Contact</h2>
          <p className="text-[14.5px] leading-[1.65] text-[var(--t-ink-secondary)]">
            For questions or bugs, open an issue on{" "}
            <a
              href={ISSUES_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="text-[var(--t-blue)] hover:underline underline-offset-4"
            >
              GitHub Issues
            </a>
            . To report a security problem privately, use{" "}
            <a
              href={SECURITY_ADVISORY_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="text-[var(--t-blue)] hover:underline underline-offset-4"
            >
              GitHub Security Advisories
            </a>
            .
          </p>
        </SurfaceTile>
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
              href="/compare"
              className="hover:text-[var(--t-ink)] transition-colors"
            >
              Compare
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
