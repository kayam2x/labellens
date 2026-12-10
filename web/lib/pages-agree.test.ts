import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { stageMetrics } from "./arch";
import { fixedHalfEven, fmtPct } from "./format";
import { buildRetrievalRows, RET_COLS } from "./metrics";
import type { MetricsResponse } from "./types";

const REPO = join(process.cwd(), "..");
const read = (p: string) => readFileSync(join(REPO, p), "utf8");
const evals = JSON.parse(read("evals/results.json"));
const v2 = JSON.parse(read("evals/report_7b_v2.txt"));
const metrics: MetricsResponse = {
  runtime: { queries: 0, abstain_rate: null, latency_ms_p50: null, latency_ms_p95: null },
  evals, evals_markdown: read("evals/results.md"), answers: null, answers_v2: v2, answers_v2_file: "report_7b_v2.txt",
};

describe("one rounding rule", () => {
  it("rounds exact ties to even and everything else like toFixed", () => {
    expect(fixedHalfEven(81.25)).toBe("81.2");
    expect(fixedHalfEven(86.25)).toBe("86.2");
    expect(fixedHalfEven(81.75)).toBe("81.8");
    expect(fixedHalfEven(86.5, 0)).toBe("86");
    expect(fixedHalfEven(87.5, 0)).toBe("88");
    expect(fixedHalfEven(87.17948717948718)).toBe("87.2");
    expect(fixedHalfEven(0.05 * 100)).toBe("5.0");
  });
  it("fmtPct uses it", () => {
    expect(fmtPct(0.8125, 1)).toBe("81.2%");
    expect(fmtPct(0.8625, 1)).toBe("86.2%");
  });
});

describe("Evals page and /architecture agree", () => {
  const { rows } = buildRetrievalRows(evals);
  const recall = RET_COLS.find((c) => c.key === "recall")!;
  const evalsPage = (system: string) => recall.fmt(rows.find((r) => r.system === system)!.recall!);

  it("hybrid and hybrid_rerank recall@8 read the same on both pages", () => {
    const hybrid = evalsPage("hybrid"), rerank = evalsPage("hybrid_rerank");
    expect([hybrid, rerank]).toEqual(["81.2", "86.2"]);
    expect(stageMetrics("rerank", metrics).headline).toContain(`${hybrid}% → ${rerank}%`);
    expect(stageMetrics("rrf", metrics).headline).toContain(`${hybrid}%`);
  });

  it("matches the committed results.md table and the README", () => {
    const md = read("evals/results.md");
    expect(md).toMatch(new RegExp(`\\| hybrid \\| ${evalsPage("hybrid")} \\|`));
    expect(md).toMatch(new RegExp(`\\| hybrid_rerank \\| ${evalsPage("hybrid_rerank")} \\|`));
    expect(read("README.md")).toContain(`${evalsPage("hybrid_rerank")}% recall@8`);
  });

  it("matches report_7b_v2.txt for the citation precision in the README", () => {
    expect(fmtPct(v2.test.citation_precision, 1)).toBe("87.2%");
    expect(read("README.md")).toContain("87.2% citation precision");
  });
});
