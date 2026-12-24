import type { Metadata } from "next";
import "./globals.css";

const SITE_URL = "https://handoff-verify.harlo.dev";

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: {
    default:
      "handoff-verify — Deterministic Transcript Verifier for AI Agent Claims",
    template: "%s — handoff-verify",
  },
  description:
    "Free, open-source ($0), zero-LLM deterministic transcript verifier to verify AI agent claims, catch hallucinated file line numbers, audit subagent handoffs, and run Claude Code Stop/SubagentStop hooks & Codex CLI transcript auditing.",
  keywords: [
    "handoff-verify",
    "verify AI agent claims",
    "catch hallucinated file line numbers",
    "Claude Code Stop hook",
    "SubagentStop",
    "audit subagent handoff",
    "deterministic transcript verifier",
    "Codex CLI transcript auditing",
    "zero LLM calls",
    "Python CLI",
  ],
  alternates: {
    canonical: "/",
  },
  openGraph: {
    type: "website",
    url: SITE_URL,
    siteName: "handoff-verify",
    title: "handoff-verify — Zero-LLM Claim & Scope Verification for AI Agents",
    description:
      "Verify path:line pointers, quoted snippets, 'no other callers' scope claims, and tool-backed action claims deterministically against Claude Code, Codex CLI, and generic JSONL transcripts.",
  },
  twitter: {
    card: "summary_large_image",
    title: "handoff-verify — Zero-LLM Claim & Scope Verification for AI Agents",
    description:
      "Deterministic Python 3.11+ CLI and Claude Code Stop/SubagentStop hook with zero runtime dependencies and sub-millisecond verification.",
  },
};

const THEME_INIT_SCRIPT = `(function(){try{var d=document.documentElement;var p=new URLSearchParams(window.location.search);var qT=p.get('theme');var t=(qT==='dark'||qT==='light')?qT:localStorage.getItem('handoff-verify-theme');if(t!=='dark'&&t!=='light'){t=window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light';}d.dataset.tonalTheme=t;d.dataset.tonalMode='pill';}catch(e){}})();`;

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link
          rel="preconnect"
          href="https://fonts.gstatic.com"
          crossOrigin="anonymous"
        />
        <link
          href="https://fonts.googleapis.com/css2?family=Google+Sans:opsz,wght@17..18,400;17..18,500;17..18,700&display=swap"
          rel="stylesheet"
        />
      </head>
      <body>{children}</body>
    </html>
  );
}
