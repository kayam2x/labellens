import { cn } from "@/lib/utils";
import type { Citation } from "@/lib/types";
import { sectionTitle } from "@/lib/format";

/** Renders answer text, turning [n] markers into clickable citation chips. */
export function AnswerText({ text, citations, active, onCite, className }: {
  text: string; citations: Citation[]; active?: number | null; onCite: (n: number) => void; className?: string;
}) {
  // keep runs like "[1][4]" (and the punctuation after them) on one line
  const parts = text.split(/((?:\s*\[\d+\])+[.,;:]?)/g);
  return (
    <p className={cn("font-serif text-[17px] leading-[1.7]", className)}>
      {parts.map((p, i) => {
        if (!/^\s*\[\d+\]/.test(p)) return <span key={i}>{p}</span>;
        const tail = p.match(/[.,;:]$/)?.[0] ?? "";
        const nums = [...p.matchAll(/\[(\d+)\]/g)].map((m) => Number(m[1]));
        return <span key={i} className="whitespace-nowrap">{" "}{nums.map((n, j) => <span key={j}>{chip(n)}</span>)}{tail}</span>;
      })}
    </p>
  );
  function chip(n: number) {
        const c = citations.find((x) => x.n === n);
        return (
          <button type="button" onClick={() => onCite(n)} disabled={!c}
            aria-label={c ? `Source ${n}: ${sectionTitle(c.section)}` : `Source ${n}`}
            title={c ? `${sectionTitle(c.section)} · v${c.version}` : "Citation pending"}
            className={cn("mx-[1px] inline-flex h-[18px] min-w-[18px] items-center justify-center rounded-[3px] px-1 align-[2px] font-mono text-[11px] font-medium transition-colors disabled:cursor-default",
              active === n ? "bg-accent text-accent-fg" : "bg-accent-soft text-accent enabled:hover:bg-accent enabled:hover:text-accent-fg")}>
            {n}
          </button>
        );
  }
}
