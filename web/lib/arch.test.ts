import { describe, expect, it } from "vitest";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { COLUMNS, EDGES, STAGES, fixed1, pct, stageMetrics, type StageId } from "./arch";
import type { MetricsResponse } from "./types";

const REPO = join(process.cwd(), "..");
const read = (p: string) => readFileSync(join(REPO, p), "utf8");
const evals = JSON.parse(read("evals/results.json"));
const v2 = JSON.parse(read("evals/report_7b_v2.txt"));
const metrics: MetricsResponse = {
  runtime: { queries: 0, abstain_rate: null, latency_ms_p50: null, latency_ms_p95: null },
  evals, evals_markdown: read("evals/results.md"), answers: null,
  answers_v2: v2, answers_v2_file: "report_7b_v2.txt",
};
const ms = (v: number) => `${Math.round(v).toLocaleString("en-US")} ms`;
const ids = STAGES.map((s) => s.id);

describe("layout", () => {
  it("has nine stages in six columns, no two in the same cell", () => {
    expect(STAGES).toHaveLength(9);
    expect(COLUMNS).toHaveLength(6);
    expect(new Set(STAGES.map((s) => s.col)).size).toBe(6);
    expect(new Set(STAGES.map((s) => `${s.col}:${s.row}`)).size).toBe(9);
  });
  it("edges only join known stages", () => {
    for (const [a, b] of EDGES) { expect(ids).toContain(a); expect(ids).toContain(b); }
  });
});

describe("source references", () => {
  const refs = STAGES.flatMap((s) => [s.code, ...(s.also ?? [])].map((r) => [s.id, r] as const));
  it.each(refs)("%s -> file exists and the symbol is on the stated line", (_id, r) => {
    expect(existsSync(join(REPO, r.file)), r.file).toBe(true);
    const line = read(r.file).split("\n")[r.line - 1] ?? "";
    expect(line, `${r.file}:${r.line}`).toContain(r.symbol);
  });
});

describe("no hand-typed numbers in node copy", () => {
  it("prose contains no percentages, latencies or point deltas", () => {
    const text = STAGES.flatMap((s) => [s.summary, ...s.how]).join("\n");
    expect(text).not.toMatch(/\d\s?%|\d\s?ms\b|\d\s?pts|recall@\d+\s*\d/i);
  });
});

describe("rounding", () => {
  it("rounds exact ties to even, like Python, and everything else like toFixed", () => {
    expect(fixed1(81.25)).toBe("81.2");
    expect(fixed1(86.25)).toBe("86.2");
    expect(fixed1(81.75)).toBe("81.8");
    expect(fixed1(78.75)).toBe("78.8");
    expect(fixed1(82.5)).toBe("82.5");
    expect(fixed1(5)).toBe("5.0");
  });
});

describe("numbers come from the payload", () => {
  it("rerank shows recall and latency before -> after, computed from results.json", () => {
    const h = evals.retrieval.hybrid, r = evals.retrieval.hybrid_rerank;
    const m = stageMetrics("rerank", metrics);
    expect(m.status).toBe("measured");
    expect(m.lines[0].value).toBe(`${pct(h["recall@k"])} → ${pct(r["recall@k"])}`);
    expect(m.lines[1].value).toBe(`${ms(h.p50_ms)} → ${ms(r.p50_ms)}`);
    expect(m.headline).toContain(pct(r["recall@k"]));
    expect(m.lines[0].source).toContain(`n=${r.n}`);
    expect(m.lines[0].source).toContain("evals/results.json");
  });
  it("BM25 and Dense show their own recall and sample size", () => {
    for (const id of ["bm25", "dense"] as const) {
      const r = evals.retrieval[id];
      const m = stageMetrics(id, metrics);
      expect(m.lines[0].value).toBe(pct(r["recall@k"]));
      expect(m.lines[0].source).toContain(`n=${r.n}`);
    }
  });
  it("RRF states honestly when fusion alone is below dense", () => {
    const h = evals.retrieval.hybrid["recall@k"], d = evals.retrieval.dense["recall@k"];
    const lines = stageMetrics("rrf", metrics).lines;
    const vsDense = lines.find((l) => l.label === "Against Dense alone")!;
    expect(Boolean(vsDense.caution)).toBe(h < d);
    expect(vsDense.value.startsWith(h < d ? "−" : "+")).toBe(true);
  });
  it("results.md and results.json agree for every retrieval row (same run)", () => {
    const md = read("evals/results.md");
    for (const [mode, r] of Object.entries<any>(evals.retrieval)) {
      const row = md.split("\n").find((l) => l.startsWith(`| ${mode} |`));
      expect(row, mode).toBeTruthy();
      expect(row!.split("|")[2].trim() + "%").toBe(pct(r["recall@k"]));
    }
  });
});

describe("answer-level stages read only the v2 report", () => {
  const polluted: MetricsResponse = { ...metrics, evals: { ...evals, answers: { ...evals.answers, abstention_accuracy: 0.537 } } };
  for (const id of ["llm", "verifier", "abstain"] as StageId[]) {
    it(`${id}: every line is labeled with report_7b_v2.txt`, () => {
      const m = stageMetrics(id, polluted);
      expect(m.status).toBe("measured");
      for (const l of m.lines) expect(l.source.startsWith("report_7b_v2.txt"), l.label).toBe(true);
    });
  }
  it("abstain gate shows the held-out test numbers with n, never the untuned full-set number", () => {
    const m = stageMetrics("abstain", polluted);
    expect(m.lines[0].value).toBe(pct(v2.test.abstention_accuracy));
    expect(m.lines[0].source).toContain(`n=${v2.test.n}`);
    expect(JSON.stringify(m)).not.toContain("53.7");
  });
  it("verifier warns when the tuned support threshold is 0", () => {
    const m = stageMetrics("verifier", metrics);
    expect(m.lines[0].value).toBe(pct(v2.test.citation_precision));
    const raw = m.lines.find((l) => l.label.startsWith("Sentences passing"))!;
    expect(raw.value).toBe(pct(v2.verifier_support_raw));
    expect(Boolean(raw.caution)).toBe(v2.chosen.LABELLENS_SUPPORT_THRESHOLD === 0);
  });
});

describe("states with no number", () => {
  it("ingest and chunking say no eval isolates them", () => {
    for (const id of ["ingest", "chunking"] as const) {
      const m = stageMetrics(id, metrics);
      expect(m.status).toBe("none");
      expect(m.lines).toHaveLength(0);
    }
  });
  it("shows nothing when metrics are missing or in mock mode", () => {
    expect(stageMetrics("rerank", null).status).toBe("unavailable");
    const mock = stageMetrics("rerank", metrics, "Mock mode");
    expect(mock.status).toBe("unavailable");
    expect(mock.lines).toHaveLength(0);
  });
  it("answer-level stages are unavailable when the v2 report is absent", () => {
    const m = stageMetrics("abstain", { ...metrics, answers_v2: null, answers_v2_file: null });
    expect(m.status).toBe("unavailable");
  });
  it("retrieval stages are unavailable when results.json has no retrieval block", () => {
    expect(stageMetrics("bm25", { ...metrics, evals: {} }).status).toBe("unavailable");
  });
});
