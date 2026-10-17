import { cn } from "@/lib/utils";
import type { Citation } from "@/lib/types";

/** Renders answer text, turning [n] markers into clickable citation chips. */
export function AnswerText({ text, citations, active, onCite }: {
  text: string; citations: Citation[]; active?: number | null; onCite: (n: number) => void;
}) {
  const parts = text.split(/(\[\d+\])/g);
  return (
    <p className="leading-7">
      {parts.map((p, i) => {
        const m = p.match(/^\[(\d+)\]$/);
        if (!m) return <span key={i}>{p}</span>;
        const n = Number(m[1]); const c = citations.find((x) => x.n === n);
        return (
          <button key={i} type="button" onClick={() => onCite(n)} disabled={!c}
            title={c ? `${c.section} · v${c.version}` : "Citation pending"}
            className={cn("mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded px-1 align-[1px] font-mono text-[11px] font-medium transition-colors",
              active === n ? "bg-accent text-accent-fg" : "bg-accent-soft text-accent hover:bg-accent hover:text-accent-fg")}>
            {n}
          </button>
        );
      })}
    </p>
  );
}
