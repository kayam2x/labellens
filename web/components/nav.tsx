"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { cn } from "@/lib/utils";
import { useEffect, useState } from "react";
import { API_MODE, STATIC, health } from "@/lib/api";

const allLinks = [{ href: "/", label: "Ask" }, { href: "/diff", label: "Label changes" }, { href: "/metrics", label: "Evals" }, { href: "/architecture", label: "Architecture" }];
// The Pages build has no backend, so only the architecture page is linked.
const links = STATIC ? allLinks.filter((l) => l.href === "/architecture") : allLinks;

export function Nav() {
  const path = usePathname();
  const [up, setUp] = useState<boolean | null>(null);
  useEffect(() => { if (API_MODE === "live" && !STATIC) health().then(setUp); }, []);
  return (
    <header className="flex h-12 shrink-0 items-center gap-4 border-b sm:gap-6 border-border px-4">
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
      <span className="ml-auto flex items-center gap-1.5 text-xs text-muted max-sm:hidden">
        {STATIC ? <a href="https://github.com/kayam2x/labellens" className="hover:text-foreground">GitHub</a> : API_MODE === "mock" ? "Mock data" : <><span className={cn("size-1.5 rounded-full", up ? "bg-ok" : up === false ? "bg-danger" : "bg-border")} aria-hidden />{up === false ? "API offline" : "Live API"}</>}
      </span>
    </header>
  );
}
