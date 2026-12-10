// Typed contracts mirroring SPEC 4.4/4.5 and docs/handoff/answer_api.md
export interface Citation {
  n: number; set_id: string; version: string | number; section: string; span: string;
  span_start?: number; span_end?: number; chunk_id?: string;
}
export interface RetrievedChunk { n?: number; chunk_id?: string; set_id: string; version: string | number; section: string; score: number; text?: string; }
export type AbstainReason = "low_retrieval_score" | "model_not_found" | "unsupported_citations" | "section_mismatch" | null;
export interface AskResponse {
  answer: string; citations: Citation[]; abstained: boolean; latency_ms: number;
  tokens: { prompt: number; completion: number };
  abstain_reason?: AbstainReason; model?: string; dropped_sentences?: string[];
  retrieved?: RetrievedChunk[]; disclaimer?: string; raw_answer?: string; repaired?: boolean;
  verification?: { sentence?: string; supported?: boolean; score?: number }[];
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
  versions: LabelVersion[]; sections: LabelSection[]; rx_otc?: string;
}
export interface DiffOp { op: "equal" | "insert" | "delete" | "replace"; from: string; to: string; }
export interface DiffSection { loinc_code: string; title: string; status: "added" | "removed" | "changed"; ops: DiffOp[]; unified?: string; }
export interface DiffResponse { set_id: string; from: string | number; to: string | number; versions?: (LabelVersion | string)[]; sections: DiffSection[]; }
export interface EvalRow { system: string; recall_at_8?: number; mrr?: number; faithfulness?: number; answer_relevance?: number; citation_precision?: number; abstention_accuracy?: number; p50_ms?: number; p95_ms?: number; cost_per_query?: number; }
export interface MetricsResponse {
  runtime: { queries: number; abstain_rate: number | null; latency_ms_p50: number | null; latency_ms_p95: number | null };
  evals: { rows?: EvalRow[]; [k: string]: unknown } | null;
  evals_markdown: string | null;
  answers?: AnswerReport | null;
  /** Answer-level report the architecture page reads, with the file it came from. */
  answers_v2?: AnswerReport | null;
  answers_v2_file?: string | null;
}
export interface AnswerSplit {
  n: number; abstention_accuracy?: number | null; balanced_accuracy: number | null; answer_rate_answerable: number | null; refusal_rate_g5: number | null;
  citation_precision: number | null; n_answered: number; by_cat: Record<string, number>;
}
export interface AnswerReport {
  llm: string; embedder?: string; n: number; n_test: number; n_tune: number;
  test: AnswerSplit; test_defaults?: AnswerSplit; tune?: AnswerSplit;
  latency_ms?: { p50: number; p95: number };
  tokens_per_query?: number;
  collected?: { tune: Record<string, number>; test: Record<string, number> };
  chosen?: { LABELLENS_MIN_SCORE: number | null; LABELLENS_SUPPORT_THRESHOLD: number; max_drop_rate: number };
  verifier_support_raw?: number;
}
