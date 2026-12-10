// Adapts evals/results.json (served by GET /metrics as `evals`) into table rows.
export interface RetRow {
  system: string; recall?: number; mrr?: number; G1?: number; G2?: number; G3?: number; G4?: number; p50_ms?: number; p95_ms?: number;
}
type Key = Exclude<keyof RetRow, "system">;
import { fixedHalfEven } from "./format";
const pct = (v: number) => fixedHalfEven(v * 100, 1);
const ms = (v: number) => (v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`);
export const RET_COLS: { key: Key; label: string; title: string; fmt: (v: number) => string; higher: boolean }[] = [
  { key: "recall", label: "Recall@8", title: "Gold section in top 8", fmt: pct, higher: true },
  { key: "mrr", label: "MRR", title: "Mean reciprocal rank", fmt: pct, higher: true },
  { key: "G1", label: "G1", title: "Single-fact recall", fmt: pct, higher: true },
  { key: "G2", label: "G2", title: "Dosing recall", fmt: pct, higher: true },
  { key: "G3", label: "G3", title: "Cross-label recall", fmt: pct, higher: true },
  { key: "G4", label: "G4", title: "Version-change recall", fmt: pct, higher: true },
  { key: "p50_ms", label: "p50", title: "Median latency", fmt: ms, higher: false },
  { key: "p95_ms", label: "p95", title: "95th percentile latency", fmt: ms, higher: false },
];

export function buildRetrievalRows(evals: Record<string, any> | null): { rows: RetRow[]; best: Partial<Record<Key, number>> } {
  if (!evals) return { rows: [], best: {} };
  const ret = (evals.retrieval ?? {}) as Record<string, any>;
  const src: any[] = Array.isArray(evals.rows) && evals.rows.length ? evals.rows
    : Object.entries(ret).map(([system, v]) => ({ system, ...(v as object) }));
  const rows: RetRow[] = src.map((r) => {
    const d = ret[r.system] ?? {};
    const cat = (r.recall_by_cat ?? d.recall_by_cat ?? {}) as Record<string, number>;
    return {
      system: String(r.system),
      recall: r.recall_at_8 ?? r["recall@k"] ?? d["recall@k"], mrr: r.mrr ?? d.mrr,
      G1: cat.G1, G2: cat.G2, G3: cat.G3, G4: cat.G4,
      p50_ms: r.p50_ms ?? d.p50_ms, p95_ms: r.p95_ms ?? d.p95_ms,
    };
  });
  const best: Partial<Record<Key, number>> = {};
  for (const c of RET_COLS) {
    const vals = rows.map((r) => r[c.key]).filter((v): v is number => typeof v === "number");
    if (vals.length > 1) best[c.key] = c.higher ? Math.max(...vals) : Math.min(...vals);
  }
  return { rows, best };
}
