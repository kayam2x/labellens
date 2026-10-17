"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { cn } from "@/lib/utils";
import { API_MODE } from "@/lib/api";

const links = [{ href: "/", label: "Ask" }, { href: "/diff", label: "Label changes" }, { href: "/metrics", label: "Evals" }];

export function Nav() {
  const path = usePathname();
  return (
    <header className="flex h-12 shrink-0 items-center gap-6 border-b border-border px-4">
      <Link href="/" className="flex items-center gap-2 font-semibold tracking-tight">
        <svg viewBox="0 0 16 16" className="size-4 text-accent" aria-hidden><rect x="1" y="1" width="14" height="14" rx="3" fill="none" stroke="currentColor" strokeWidth="1.5"/><path d="M4 6h8M4 9h5" stroke="currentColor" strokeWidth="1.5"/><rect x="9" y="8" width="4" height="2.5" fill="var(--mark)"/></svg>
        LabelLens
      </Link>
      <nav className="flex gap-1 text-sm">
        {links.map((l) => (
          <Link key={l.href} href={l.href} className={cn("rounded px-2.5 py-1 text-muted hover:text-foreground",
            path === l.href && "bg-surface-2 text-foreground")}>{l.label}</Link>
        ))}
      </nav>
      <span className="ml-auto font-mono text-xs text-muted">{API_MODE === "mock" ? "mock data" : "live api"}</span>
    </header>
  );
}
