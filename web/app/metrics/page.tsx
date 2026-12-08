"use client";
import { Fragment, useEffect, useState } from "react";
import { getMetrics } from "@/lib/api";
import type { MetricsResponse } from "@/lib/types";
import { buildRetrievalRows, RET_COLS } from "@/lib/metrics";
import { fmtMs, fmtPct, mdSections, type MdBlock } from "@/lib/format";
import { cn } from "@/lib/utils";

function Inline({ text }: { text: string }) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return <>{parts.map((p, i) => p.startsWith("**") ? <strong key={i} className="font-semibold">{p.slice(2, -2)}</strong>
    : p.startsWith("`") ? <code key={i} className="font-mono text-[0.9em]">{p.slice(1, -1)}</code> : <Fragment key={i}>{p}</Fragment>)}</>;
}

function Blocks({ blocks }: { blocks: MdBlock[] }) {
  return (
    <div className="space-y-4">
      {blocks.map((b, i) => b.kind === "table" ? (
        <div key={i} className="overflow-x-auto">
          <table className="w-full min-w-[560px] text-sm">
            <thead><tr className="border-b border-foreground/70 text-left text-xs text-muted">{b.head.map((h, j) => <th key={j} className={cn("py-2 font-medium", j ? "pl-4 text-right" : "pr-4")}><Inline text={h} /></th>)}</tr></thead>
            <tbody>{b.rows.map((r, k) => <tr key={k} className="border-b border-border">{r.map((c, j) => <td key={j} className={cn("py-2 align-top", j ? "tabular pl-4 text-right font-mono" : "pr-4")}><Inline text={c} /></td>)}</tr>)}</tbody>
          </table>
        </div>
      ) : b.kind === "list" ? (
        <ul key={i} className="max-w-prose list-disc space-y-2 pl-5 text-sm leading-relaxed text-muted marker:text-border">{b.items.map((it, j) => <li key={j}><Inline text={it} /></li>)}</ul>
      ) : b.kind === "h" ? <h3 key={i} className="font-semibold"><Inline text={b.text} /></h3>
        : <p key={i} className="max-w-prose text-sm leading-relaxed text-muted"><Inline text={b.text} /></p>)}
    </div>
  );
}

export default function MetricsPage() {
  const [m, setM] = useState<MetricsResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { getMetrics().then(setM).catch((e) => setErr(e.message)); }, []);
  const { rows, best } = buildRetrievalRows(m?.evals ?? null);
  const ev = (m?.evals ?? {}) as Record<string, any>;
  const md = m?.evals_markdown ? mdSections(m.evals_markdown) : [];
  const a = m?.answers ?? null;
  const e2e = a ? [] : md.filter((s) => /end-to-end/i.test(s.title) && !/retrieval/i.test(s.title));
  const notes = md.filter((s) => /note/i.test(s.title));

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl px-4 py-8 sm:px-6">
        <h1 className="font-serif text-[32px] font-semibold leading-tight tracking-[-0.01em]">Evaluation</h1>
        <p className="mt-2 max-w-prose text-[15px] text-muted">
          {ev.golden?.n ? `Golden set of ${ev.golden.n} questions across ${Object.keys(ev.golden.by_cat ?? {}).join(", ")}.` : "Golden-set results."}
          {" "}G1 single-fact, G2 dosing, G3 cross-label, G4 version changes, G5 unanswerable.
        </p>
        {err && <p className="mt-6 text-sm text-danger">Could not load /metrics: {err}. Start the API on port 8000.</p>}
        {!m && !err && <p className="mt-6 text-sm text-muted">Loading…</p>}
        {m && (
          <>
            <dl className="mt-8 grid grid-cols-2 border-y border-border sm:grid-cols-4">
              {[["Queries this session", String(m.runtime.queries)], ["Abstain rate", fmtPct(m.runtime.abstain_rate)],
                ["Latency p50", fmtMs(m.runtime.latency_ms_p50)], ["Latency p95", fmtMs(m.runtime.latency_ms_p95)]].map(([k, v], i) => (
                <div key={k} className={cn("py-3 pr-4", i > 1 && "max-sm:border-t max-sm:border-border")}>
                  <dt className="text-xs text-muted">{k}</dt><dd className="tabular mt-1 font-mono text-lg">{v}</dd>
                </div>
              ))}
            </dl>

            <section className="mt-12">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="font-serif text-xl font-semibold">Retrieval baselines</h2>
                <p className="text-xs text-muted">{ev.env?.embedder && <>Embedder <span className="font-mono">{ev.env.embedder}</span> · reranker <span className="font-mono">{ev.env.reranker}</span> · </>}{ev.generated_at && `run ${ev.generated_at}`}</p>
              </div>
              {rows.length > 0 ? (
                <div className="mt-4 overflow-x-auto">
                  <table className="w-full min-w-[680px] text-sm">
                    <thead><tr className="border-b border-foreground/70 text-left text-xs text-muted">
                      <th className="py-2 pr-4 font-medium">System</th>
                      {RET_COLS.map((c) => <th key={c.key} className="py-2 pl-4 text-right font-medium" title={c.title}>{c.label}</th>)}
                    </tr></thead>
                    <tbody>
                      {rows.map((r) => (
                        <tr key={r.system} className="border-b border-border">
                          <td className="py-2 pr-4 font-mono text-[13px]">{r.system}</td>
                          {RET_COLS.map((c) => { const v = r[c.key]; const isBest = typeof v === "number" && best[c.key] === v; return (
                            <td key={c.key} className={cn("tabular py-2 pl-4 text-right font-mono", isBest && "font-semibold text-accent")}>{typeof v === "number" ? c.fmt(v) : "—"}</td>
                          ); })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <p className="mt-2 text-xs text-muted">Recall@{ev.k ?? 8} and MRR in percent over answerable questions; per-category columns are recall. Best value per column in teal.</p>
                </div>
              ) : <p className="mt-3 text-sm text-muted">No structured results yet. Run <code className="font-mono">make eval</code> to write evals/results.json.</p>}
            </section>

            {a && (
              <section className="mt-12">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <h2 className="font-serif text-xl font-semibold">End-to-end answers</h2>
                  <p className="text-xs text-muted">Generator <span className="font-mono">{a.llm}</span> · held-out test split, {a.test.n} questions</p>
                </div>
                <dl className="mt-4 grid grid-cols-2 border-y border-border sm:grid-cols-4">
                  {[["Balanced accuracy", a.test.balanced_accuracy], ["Answer rate", a.test.answer_rate_answerable],
                    ["Unanswerable refused", a.test.refusal_rate_g5], ["Citation precision", a.test.citation_precision]].map(([k, v]) => (
                    <div key={String(k)} className="py-3 pr-4">
                      <dt className="text-xs text-muted">{k}</dt>
                      <dd className="tabular mt-1 font-mono text-lg">{typeof v === "number" ? fmtPct(v, 1) : "—"}</dd>
                    </div>
                  ))}
                </dl>
                <p className="mt-3 max-w-prose text-xs leading-relaxed text-muted">
                  Thresholds were tuned on {a.n_tune} questions and scored on the other {a.n_test}, so the test numbers are not tuned on.
                  {a.test_defaults && <> With untuned defaults the same split scored {fmtPct(a.test_defaults.balanced_accuracy ?? 0, 1)} balanced accuracy.</>}
                  {" "}The test split holds only {a.test.n_answered} answered questions, so per-category figures are indicative, not precise.
                  {a.latency_ms && <> Latency p50 {fmtMs(a.latency_ms.p50)}, p95 {fmtMs(a.latency_ms.p95)} on a laptop CPU.</>}
                </p>
              </section>
            )}

            {e2e.map((s) => (
              <section key={s.title} className="mt-12">
                <h2 className="font-serif text-xl font-semibold">{s.title}</h2>
                <div className="mt-4"><Blocks blocks={s.blocks} /></div>
              </section>
            ))}
            {notes.map((s) => (
              <section key={s.title} className="mt-12 border-t border-border pt-6">
                <h2 className="font-serif text-lg font-semibold">{s.title}</h2>
                <div className="mt-3"><Blocks blocks={s.blocks} /></div>
              </section>
            ))}
          </>
        )}
      </div>
    </div>
  );
}
