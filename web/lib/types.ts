// Typed contracts mirroring SPEC 4.4/4.5 and docs/handoff/answer_api.md
export interface Citation {
  n: number; set_id: string; version: string | number; section: string; span: string;
  span_start?: number; span_end?: number; chunk_id?: string;
}
export interface RetrievedChunk { n?: number; chunk_id?: string; set_id: string; version: string | number; section: string; score: number; text: string; }
export type AbstainReason = "low_retrieval_score" | "model_not_found" | "unsupported_citations" | null;
export interface AskResponse {
  answer: string; citations: Citation[]; abstained: boolean; latency_ms: number;
  tokens: { prompt: number; completion: number };
  abstain_reason?: AbstainReason; model?: string; dropped_sentences?: string[];
  retrieved?: RetrievedChunk[]; disclaimer?: string;
}
export type AskEvent =
  | { type: "token"; text: string }
  | { type: "answer"; answer: string; abstained: boolean }
  | { type: "citations"; citations: Citation[] }
  | { type: "done"; response: AskResponse }
  | { type: "error"; error: string; detail?: string };
export interface LabelSection { id?: string | number; loinc_code: string; title: string; text: string; tables?: unknown[]; }
export interface LabelVersion { version: string | number; effective_time: string; }
export interface LabelDoc {
  set_id: string; version: string | number; effective_time: string; brand?: string; generic?: string;
  versions: LabelVersion[]; sections: LabelSection[];
}
export interface DiffOp { op: "equal" | "insert" | "delete" | "replace"; from: string; to: string; }
export interface DiffSection { loinc_code: string; title: string; status: "added" | "removed" | "changed"; ops: DiffOp[]; unified?: string; }
export interface DiffResponse { set_id: string; from: string | number; to: string | number; versions?: LabelVersion[]; sections: DiffSection[]; }
export interface EvalRow { system: string; recall_at_8?: number; mrr?: number; faithfulness?: number; answer_relevance?: number; citation_precision?: number; abstention_accuracy?: number; p50_ms?: number; p95_ms?: number; cost_per_query?: number; }
export interface MetricsResponse {
  runtime: { queries: number; abstain_rate: number; latency_ms_p50: number | null; latency_ms_p95: number | null };
  evals: { rows?: EvalRow[]; [k: string]: unknown } | null;
  evals_markdown: string | null;
}
