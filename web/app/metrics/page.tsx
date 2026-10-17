"use client";
import { useEffect, useState } from "react";
import { getMetrics } from "@/lib/api";
import type { EvalRow, MetricsResponse } from "@/lib/types";

const COLS: { key: keyof EvalRow; label: string; fmt: (v: number) => string }[] = [
  { key: "recall_at_8", label: "Recall@8", fmt: (v) => v.toFixed(2) },
  { key: "mrr", label: "MRR", fmt: (v) => v.toFixed(2) },
  { key: "faithfulness", label: "Faithfulness", fmt: (v) => v.toFixed(2) },
  { key: "citation_precision", label: "Cite prec.", fmt: (v) => v.toFixed(2) },
  { key: "abstention_accuracy", label: "Abstain acc.", fmt: (v) => v.toFixed(2) },
  { key: "p50_ms", label: "p50 ms", fmt: (v) => String(Math.round(v)) },
  { key: "p95_ms", label: "p95 ms", fmt: (v) => String(Math.round(v)) },
];
const HIGHER_BETTER = new Set(["recall_at_8", "mrr", "faithfulness", "citation_precision", "abstention_accuracy"]);

function Stat({ label, value }: { label: string; value: string }) {
  return <div className="bg-surface px-4 py-3"><div className="text-xs text-muted">{label}</div><div className="tabular mt-1 font-mono text-xl">{value}</div></div>;
}

export default function MetricsPage() {
  const [m, setM] = useState<MetricsResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { getMetrics().then(setM).catch((e) => setErr(e.message)); }, []);
  const rows = (m?.evals?.rows ?? []) as EvalRow[];
  const best = (k: keyof EvalRow) => {
    const vals = rows.map((r) => r[k]).filter((v): v is number => typeof v === "number");
    return HIGHER_BETTER.has(k) ? Math.max(...vals) : Math.min(...vals);
  };

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl px-5 py-8">
        <h1 className="text-2xl font-semibold tracking-tight">Evaluation</h1>
        <p className="mt-1 text-sm text-muted">Golden set of 300 questions across G1–G5. Best value per column in bold.</p>
        {err && <p className="mt-6 text-sm text-danger">{err}</p>}
        {m && (
          <>
            <div className="mt-6 grid grid-cols-2 gap-px overflow-hidden rounded-md sm:grid-cols-4">
              <Stat label="Queries served" value={String(m.runtime.queries)} />
              <Stat label="Abstain rate" value={`${(m.runtime.abstain_rate * 100).toFixed(0)}%`} />
              <Stat label="Latency p50" value={m.runtime.latency_ms_p50 != null ? `${Math.round(m.runtime.latency_ms_p50)} ms` : "—"} />
              <Stat label="Latency p95" value={m.runtime.latency_ms_p95 != null ? `${Math.round(m.runtime.latency_ms_p95)} ms` : "—"} />
            </div>
            <h2 className="mt-10 font-semibold">Retrieval baselines</h2>
            {rows.length > 0 ? (
              <div className="mt-3 overflow-x-auto">
                <table className="w-full min-w-[640px] text-sm">
                  <thead><tr className="border-b border-border text-left text-xs text-muted"><th className="py-2 pr-4 font-medium">System</th>{COLS.map((c) => <th key={c.key} className="py-2 pl-3 text-right font-medium">{c.label}</th>)}</tr></thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr key={r.system} className="border-b border-border">
                        <td className="py-2 pr-4">{r.system}</td>
                        {COLS.map((c) => { const v = r[c.key]; return (
                          <td key={c.key} className={`tabular py-2 pl-3 text-right font-mono ${typeof v === "number" && v === best(c.key) ? "font-semibold text-accent" : ""}`}>{typeof v === "number" ? c.fmt(v) : "—"}</td>
                        ); })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : m.evals_markdown ? <pre className="mt-3 overflow-x-auto rounded-md bg-surface p-4 font-mono text-xs">{m.evals_markdown}</pre>
              : <p className="mt-3 rounded-md bg-surface p-4 text-sm text-muted">No eval results yet. Run <code className="font-mono">make eval</code> to write evals/results.json.</p>}
          </>
        )}
      </div>
    </div>
  );
}
