// Pipeline stages for the /architecture page, plus the pure function that turns /metrics into the
// numbers each stage shows. No measured number is typed in this file: every figure is read from the
// payload at render time, and lib/arch.test.ts fails if prose here contains one.
import type { AnswerReport, MetricsResponse } from "./types";

export type StageId =
  | "ingest" | "chunking" | "bm25" | "dense" | "rrf" | "rerank" | "llm" | "verifier" | "abstain";

export interface CodeRef { file: string; line: number; symbol: string }

export interface Stage {
  id: StageId;
  label: string;
  /** Column 0-5 and row 0-1 in the one-row, six-column layout. */
  col: number;
  row: number;
  summary: string;
  how: string[];
  /** Where the stage lives; the test checks `symbol` is on `line` of `file`. */
  code: CodeRef;
  also?: CodeRef[];
}

export const COLUMNS: { title: string; sub: string }[] = [
  { title: "Index", sub: "offline" },
  { title: "Retrieve", sub: "in parallel" },
  { title: "Fuse", sub: "one ranked list" },
  { title: "Rerank", sub: "re-score the top" },
  { title: "Generate", sub: "write the answer" },
  { title: "Check", sub: "verify, or refuse" },
];

export const STAGES: Stage[] = [
  {
    id: "ingest", label: "Ingest", col: 0, row: 0,
    summary: "Downloads FDA prescription drug labels and saves every version of each one.",
    how: [
      "Keeps prescription labels and skips records that cannot be parsed.",
      "openFDA only carries the latest version, so older versions come from the DailyMed version history.",
      "Each label's content is hashed, so an unchanged version is not stored twice.",
    ],
    code: { file: "src/labellens/ingest/pipeline.py", line: 11, symbol: "def ingest_records" },
    also: [{ file: "src/labellens/ingest/dailymed.py", line: 1, symbol: "DailyMed SPL version history" }],
  },
  {
    id: "chunking", label: "Section chunking", col: 0, row: 1,
    summary: "Cuts each label into pieces along its own section and subsection headings.",
    how: [
      "One chunk per numbered subsection, such as 2.2 Renal impairment, so an answer stays in one place.",
      "Long sections are split into overlapping windows, and each chunk starts with the drug name and section title.",
      "Tables become their own chunks, stored as text for search and as raw rows for exact values.",
    ],
    code: { file: "src/labellens/index/chunking.py", line: 134, symbol: "def chunks_from_db" },
  },
  {
    id: "bm25", label: "BM25", col: 1, row: 0,
    summary: "Keyword search. Good when the question uses the label's own words.",
    how: [
      "Scores every chunk by how many of the question's words it contains, weighting rare words more.",
      "Misses paraphrases: a question about kidney trouble will not match a chunk that says renal impairment.",
    ],
    code: { file: "src/labellens/index/store.py", line: 36, symbol: "def bm25_search" },
  },
  {
    id: "dense", label: "Dense", col: 1, row: 1,
    summary: "Meaning-based search. Good when the question and the label use different words.",
    how: [
      "Turns the question and every chunk into vectors with a small embedding model, then compares them.",
      "Handles paraphrase well, and can miss exact names or numbers that BM25 catches.",
    ],
    code: { file: "src/labellens/index/store.py", line: 47, symbol: "def dense_search" },
    also: [{ file: "src/labellens/index/models.py", line: 52, symbol: "class STEmbedder" }],
  },
  {
    id: "rrf", label: "RRF", col: 2, row: 0,
    summary: "Merges the BM25 and Dense lists into one ranking by rank position, not by score.",
    how: [
      "Reciprocal rank fusion gives each chunk a credit that shrinks with its rank in each list and adds the credits up.",
      "Rank positions are comparable between the two methods; their raw scores are not, which is why fusion uses ranks.",
      "Also keeps the top candidates for the next stage, and adds extra lists when the question names specific drugs.",
    ],
    code: { file: "src/labellens/retrieve/core.py", line: 149, symbol: "def rrf" },
  },
  {
    id: "rerank", label: "Rerank", col: 3, row: 0,
    summary: "A second model reads the question and each candidate together and re-scores the top few.",
    how: [
      "A cross-encoder sees the question and one chunk at the same time, so it judges relevance more carefully than either search above.",
      "It is slow because it runs once per candidate, so only the top fused candidates are reranked.",
      "This is where the pipeline trades time for recall.",
    ],
    code: { file: "src/labellens/retrieve/core.py", line: 240, symbol: 'if mode == "hybrid_rerank"' },
    also: [{ file: "src/labellens/index/models.py", line: 99, symbol: "class CEReranker" }],
  },
  {
    id: "llm", label: "LLM", col: 4, row: 0,
    summary: "A local model writes the answer from the retrieved chunks and must cite them as [n].",
    how: [
      "By default it runs on your own machine through Ollama, so no label text or question leaves it.",
      "The prompt forces a numbered citation on each claim and allows NOT_FOUND when the sources do not say.",
      "If the first draft has no citations, it gets one retry with a format reminder.",
    ],
    code: { file: "src/labellens/answer/llm.py", line: 16, symbol: "class OllamaLLM" },
    also: [{ file: "src/labellens/answer/pipeline.py", line: 91, symbol: "msgs = build_messages" }],
  },
  {
    id: "verifier", label: "Verifier", col: 5, row: 0,
    summary: "Checks every sentence of the draft against the chunk it cites and drops what it cannot support.",
    how: [
      "Splits the answer into sentences and reads the [n] markers, in the many formats small models write them.",
      "Scores each sentence against its cited chunk, and rejects a sentence that names a drug the cited chunk does not belong to.",
      "Only sentences that pass reach the user, and each citation points to the exact span that supports it.",
    ],
    code: { file: "src/labellens/answer/verify.py", line: 264, symbol: "def verify" },
  },
  {
    id: "abstain", label: "Abstain gate", col: 5, row: 1,
    summary: "Decides to refuse, with a plain reason, instead of guessing.",
    how: [
      "Before the model runs: refuses when the best retrieved chunk scores below a minimum (when one is set), or when the question is outside US labels or names a drug that is not in the set.",
      "After the model runs: refuses when too many sentences fail verification, or when the model itself says NOT_FOUND.",
      "Refusing is a designed outcome here. The cost is that some answerable questions are held back too.",
    ],
    code: { file: "src/labellens/answer/pipeline.py", line: 73, symbol: "def retrieval_ok" },
    also: [
      { file: "src/labellens/answer/scope.py", line: 62, symbol: "class ScopeGate" },
      { file: "src/labellens/answer/pipeline.py", line: 118, symbol: "vr.drop_rate > self.max_drop_rate" },
    ],
  },
];

export const EDGES: [StageId, StageId][] = [
  ["ingest", "chunking"], ["chunking", "bm25"], ["chunking", "dense"],
  ["bm25", "rrf"], ["dense", "rrf"], ["rrf", "rerank"], ["rerank", "llm"],
  ["llm", "verifier"], ["verifier", "abstain"],
];

// ---- metrics ----------------------------------------------------------------------------------

export interface MetricLine {
  label: string;
  value: string;
  note?: string;
  /** File name, split and sample size, so no number appears without its origin. */
  source: string;
  caution?: boolean;
}
export interface StageMetrics {
  status: "measured" | "none" | "unavailable";
  lines: MetricLine[];
  /** Short text for the node card. */
  headline: string;
  message?: string;
}

interface RetrievalRow { "recall@k": number; mrr: number; n: number; p50_ms: number; p95_ms: number }
type Metrics = MetricsResponse | null;

/** One decimal, rounding an exact tie to the even digit. results.md is written by Python, which does this
 *  (81.25 -> 81.2); JavaScript's toFixed rounds the same tie up (81.3), so the page would disagree with the file. */
export function fixed1(x: number): string {
  const tie = Number.isInteger(x * 4) && !Number.isInteger(x * 2);   // exactly x.25 or x.75 in binary
  if (!tie) return x.toFixed(1);
  const t = x * 10, lo = Math.floor(t);
  return ((lo % 2 === 0 ? lo : lo + 1) / 10).toFixed(1);
}
export const pct = (v: number) => `${fixed1(v * 100)}%`;
const ms = (v: number) => `${Math.round(v).toLocaleString("en-US")} ms`;
const num = (v: number) => Math.round(v).toLocaleString("en-US");
const pts = (a: number, b: number) => {
  const d = (b - a) * 100;
  return `${d >= 0 ? "+" : "−"}${fixed1(Math.abs(d))} pts`;
};
const isNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

function retrieval(m: Metrics, mode: string): RetrievalRow | null {
  const r = (m?.evals as { retrieval?: Record<string, RetrievalRow> } | null | undefined)?.retrieval?.[mode];
  return r && isNum(r["recall@k"]) && isNum(r.p50_ms) ? r : null;
}
function evalsMeta(m: Metrics) {
  const e = (m?.evals ?? {}) as { k?: number; generated_at?: string };
  return { k: isNum(e.k) ? e.k : 8, at: e.generated_at };
}
function retSource(m: Metrics, row: RetrievalRow) {
  const { at } = evalsMeta(m);
  return `evals/results.json (written with results.md) · n=${row.n} answerable questions${at ? ` · run ${at}` : ""}`;
}

function answers(m: Metrics): { a: AnswerReport; file: string } | null {
  const a = m?.answers_v2, file = m?.answers_v2_file;
  return a && file && a.test ? { a, file } : null;
}

const NONE = (message: string): StageMetrics => ({ status: "none", lines: [], headline: "No isolated eval", message });
const UNAVAILABLE = (message: string): StageMetrics => ({ status: "unavailable", lines: [], headline: "Metrics unavailable", message });

/** What each stage shows. `unavailableReason` is set when metrics cannot be trusted (mock mode, API down). */
export function stageMetrics(id: StageId, m: Metrics, unavailableReason?: string): StageMetrics {
  if (id === "ingest") return NONE("No eval measures ingest on its own. Its output is checked indirectly, because every number below depends on it.");
  if (id === "chunking") return NONE("No eval compares chunking strategies yet, so there is no number to show. Comparing section chunks with fixed-size chunks would be a separate experiment.");
  if (unavailableReason) return UNAVAILABLE(unavailableReason);
  if (!m) return UNAVAILABLE("The metrics endpoint did not answer. Start the API with `make api` and reload.");

  const { k } = evalsMeta(m);
  const R = `Recall@${k}`;

  if (id === "bm25" || id === "dense") {
    const r = retrieval(m, id);
    if (!r) return UNAVAILABLE(`No ${id} row in evals/results.json.`);
    const src = retSource(m, r);
    return {
      status: "measured", headline: `${R} ${pct(r["recall@k"])}`,
      lines: [
        { label: `${R}, this method alone`, value: pct(r["recall@k"]), source: src,
          note: "Share of answerable questions where the right section is in the top results." },
        { label: "Median latency", value: ms(r.p50_ms), source: src },
      ],
    };
  }

  if (id === "rrf") {
    const h = retrieval(m, "hybrid"), b = retrieval(m, "bm25"), d = retrieval(m, "dense");
    if (!h) return UNAVAILABLE("No hybrid row in evals/results.json.");
    const src = retSource(m, h);
    const lines: MetricLine[] = [
      { label: `${R}, BM25 + Dense fused`, value: pct(h["recall@k"]), source: src },
    ];
    if (b) lines.push({ label: "Against BM25 alone", value: pts(b["recall@k"], h["recall@k"]), source: src });
    if (d) lines.push({
      label: "Against Dense alone", value: pts(d["recall@k"], h["recall@k"]), source: src,
      caution: h["recall@k"] < d["recall@k"],
      note: h["recall@k"] < d["recall@k"]
        ? "Fusion on its own did not beat the dense search here. The gain in this pipeline comes from the rerank stage that follows."
        : undefined,
    });
    lines.push({ label: "Median latency", value: ms(h.p50_ms), source: src });
    return { status: "measured", headline: `${R} ${pct(h["recall@k"])}`, lines };
  }

  if (id === "rerank") {
    const h = retrieval(m, "hybrid"), r = retrieval(m, "hybrid_rerank");
    if (!h || !r) return UNAVAILABLE("Needs the hybrid and hybrid_rerank rows in evals/results.json.");
    const src = retSource(m, r);
    const slower = h.p50_ms > 0 ? r.p50_ms / h.p50_ms : null;
    return {
      status: "measured", headline: `${R} ${pct(h["recall@k"])} → ${pct(r["recall@k"])}`,
      lines: [
        { label: `${R}, before → after rerank`, value: `${pct(h["recall@k"])} → ${pct(r["recall@k"])}`, source: src,
          note: `${pts(h["recall@k"], r["recall@k"])} from adding the cross-encoder.` },
        { label: "Median latency, before → after", value: `${ms(h.p50_ms)} → ${ms(r.p50_ms)}`, source: src, caution: true,
          note: slower ? `About ${slower.toFixed(0)}× slower. This is the price of the recall gain.` : undefined },
        { label: "Slowest 5% of queries (p95), before → after", value: `${ms(h.p95_ms)} → ${ms(r.p95_ms)}`, source: src },
        { label: "MRR, before → after", value: `${pct(h.mrr)} → ${pct(r.mrr)}`, source: src,
          note: "How high the right section sits in the list, not only whether it is in it." },
      ],
    };
  }

  const ans = answers(m);
  const need = "Needs the answer-level report. Check that evals/report_7b_v2.txt exists.";
  if (!ans) return UNAVAILABLE(need);
  const { a, file } = ans;
  const t = a.test;
  const nG5 = a.collected?.test?.G5;
  const testSrc = `${file} · held-out test split · n=${t.n}`;
  const allSrc = `${file} · all ${a.n} questions (tune + test)`;

  if (id === "llm") {
    if (!a.latency_ms) return UNAVAILABLE(need);
    const lines: MetricLine[] = [
      { label: "Model", value: a.llm, source: file },
      { label: "Median end-to-end latency", value: ms(a.latency_ms.p50), source: allSrc,
        note: `Slowest 5%: ${ms(a.latency_ms.p95)}. Covers the whole question, not only generation.` },
    ];
    if (isNum(a.tokens_per_query)) lines.push({ label: "Tokens per question", value: num(a.tokens_per_query), source: allSrc });
    lines.push({
      label: "Answer quality", value: "see Verifier and Abstain gate", source: file,
      note: "No eval separates the model's contribution from retrieval and verification.",
    });
    return { status: "measured", headline: `p50 ${ms(a.latency_ms.p50)}`, lines };
  }

  if (id === "verifier") {
    const lines: MetricLine[] = [];
    if (isNum(t.citation_precision)) lines.push({
      label: "Citation precision", value: pct(t.citation_precision), source: testSrc,
      note: `Measured on the ${t.n_answered} questions that were answered, so treat it as indicative.`,
    });
    if (isNum(a.verifier_support_raw)) {
      const thr = a.chosen?.LABELLENS_SUPPORT_THRESHOLD;
      lines.push({
        label: "Sentences passing the support check", value: pct(a.verifier_support_raw), source: allSrc, caution: thr === 0,
        note: thr === 0
          ? "The tuned support threshold is 0.0, so this counts any sentence with a valid citation. It does not show that the text supports the claim."
          : isNum(thr) ? `Counted at a support threshold of ${thr}.` : undefined,
      });
    }
    if (!lines.length) return UNAVAILABLE(need);
    return { status: "measured", headline: isNum(t.citation_precision) ? `Citation precision ${pct(t.citation_precision)}` : "See details", lines };
  }

  if (id === "abstain") {
    const lines: MetricLine[] = [];
    if (isNum(t.abstention_accuracy)) lines.push({
      label: "Abstention accuracy", value: pct(t.abstention_accuracy), source: testSrc,
      note: "Share of test questions where answering or refusing was the right call. Thresholds were tuned on a separate half.",
    });
    if (isNum(t.refusal_rate_g5)) lines.push({
      label: "Unanswerable questions refused",
      value: isNum(nG5) ? `${Math.round(t.refusal_rate_g5 * nG5)} of ${nG5}` : pct(t.refusal_rate_g5), source: testSrc,
    });
    if (isNum(t.answer_rate_answerable)) {
      const nAns = isNum(nG5) ? t.n - nG5 : null;
      lines.push({
        label: "Answerable questions answered", caution: true,
        value: nAns ? `${pct(t.answer_rate_answerable)} (${t.n_answered} of ${nAns})` : pct(t.answer_rate_answerable), source: testSrc,
        note: "The cost of refusing: the gate also holds back some questions the labels can answer.",
      });
    }
    const d = a.test_defaults;
    if (d && isNum(d.abstention_accuracy)) lines.push({
      label: "Same split, untuned default thresholds", value: pct(d.abstention_accuracy), source: `${file} · held-out test split · n=${d.n}`,
    });
    if (!lines.length) return UNAVAILABLE(need);
    return { status: "measured", headline: isNum(t.abstention_accuracy) ? `Abstention accuracy ${pct(t.abstention_accuracy)}` : "See details", lines };
  }

  return NONE("No metric is defined for this stage.");
}
