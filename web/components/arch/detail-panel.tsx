import type { Stage, StageMetrics } from "@/lib/arch";
import { cn } from "@/lib/utils";

export function DetailPanel({ stage, index, metrics }: { stage: Stage; index: number; metrics: StageMetrics }) {
  const refs = [stage.code, ...(stage.also ?? [])];
  return (
    <section aria-live="polite" aria-label={`${stage.label} details`} className="mx-auto grid max-w-6xl gap-x-10 gap-y-6 px-4 py-6 sm:px-6 md:grid-cols-2">
      <div className="space-y-5">
        <div>
          <p className="font-mono text-xs text-muted tabular">Stage {String(index).padStart(2, "0")} of 09</p>
          <h2 className="mt-1 font-serif text-2xl font-semibold tracking-[-0.01em]">{stage.label}</h2>
          <p className="mt-2 max-w-prose text-[15px] leading-relaxed">{stage.summary}</p>
        </div>
        <div>
          <h3 className="text-xs font-medium uppercase tracking-wider text-muted">How it works</h3>
          <ul className="mt-2 max-w-prose list-disc space-y-1.5 pl-5 text-sm leading-relaxed text-muted marker:text-border">
            {stage.how.map((h) => <li key={h}>{h}</li>)}
          </ul>
        </div>
        <div>
          <h3 className="text-xs font-medium uppercase tracking-wider text-muted">Source</h3>
          <ul className="mt-2 space-y-1 font-mono text-[12px] leading-relaxed">
            {refs.map((r, i) => (
              <li key={r.file + r.line} className={cn(i === 0 ? "text-foreground" : "text-muted")}>
                {r.file}:{r.line} <span className="text-muted">{r.symbol}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      <div>
        <h3 className="text-xs font-medium uppercase tracking-wider text-muted">Measured</h3>
        {metrics.status !== "measured" ? (
          <p className="mt-2 max-w-prose rounded-md border border-dashed border-border px-4 py-3 text-sm leading-relaxed text-muted">
            {metrics.message}
          </p>
        ) : (
          <dl className="mt-2 divide-y divide-border border-y border-border">
            {metrics.lines.map((l) => (
              <div key={l.label} className="py-3">
                <dt className="text-xs text-muted">{l.label}</dt>
                <dd className={cn("mt-0.5 font-mono text-xl tabular", l.caution ? "text-[oklch(0.82_0.1_85)]" : "text-foreground")}>{l.value}</dd>
                {l.note && <p className="mt-1 max-w-prose text-[13px] leading-snug text-muted">{l.note}</p>}
                <p className="mt-1 font-mono text-[11px] leading-snug text-muted/80">{l.source}</p>
              </div>
            ))}
          </dl>
        )}
      </div>
    </section>
  );
}
