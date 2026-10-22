import { describe, expect, it } from "vitest";
import { cleanName, fmtDate, fmtMs, locateSpan, mdSections, parseMarkdown, sectionTitle, stripChunkHeader, versionList } from "./format";
import { buildRetrievalRows } from "./metrics";
import { parseSSE } from "./api";

describe("format", () => {
  it("maps LOINC codes to titles and passes titles through", () => {
    expect(sectionTitle("34068-7")).toBe("Dosage and Administration");
    expect(sectionTitle("99999-9")).toBe("Section 99999-9");
    expect(sectionTitle("Drug Interactions")).toBe("Drug Interactions");
  });
  it("collapses doubled openFDA brand names", () => {
    expect(cleanName("PHYTONADIONE PHYTONADIONE")).toBe("Phytonadione");
    expect(cleanName("ENULOSE")).toBe("Enulose");
    expect(cleanName("Coumadin")).toBe("Coumadin");
    expect(cleanName(undefined)).toBe("");
  });
  it("formats openFDA dates", () => {
    expect(fmtDate("20190530")).toBe("30 May 2019");
    expect(fmtDate("2024-08-12")).toBe("12 Aug 2024");
  });
  it("strips the chunk header and finds the real API span in section text", () => {
    const span = "Travoprost Ophthalmic Solution/0.004% - Dosage and Administration: 2 DOSAGE AND ADMINISTRATION The recommended dosage is one drop in the affected eye(s) once daily in the evening.";
    expect(stripChunkHeader(span).startsWith("2 DOSAGE")).toBe(true);
    const text = "2 DOSAGE AND ADMINISTRATION The recommended dosage is one drop in the affected eye(s) once daily in the evening. More text.";
    const loc = locateSpan(text, span)!;
    expect(text.slice(loc.start, loc.end)).toMatch(/^2 DOSAGE.*evening\.$/);
  });
  it("locates spans despite whitespace differences", () => {
    const text = "Alpha  beta\n gamma delta epsilon zeta eta theta.";
    const loc = locateSpan(text, "beta gamma delta epsilon zeta")!;
    expect(text.slice(loc.start, loc.end)).toBe("beta\n gamma delta epsilon zeta");
    expect(locateSpan(text, "not present anywhere in here")).toBeNull();
  });
  it("normalizes diff versions and ms", () => {
    expect(versionList(["5", "7"])).toEqual([{ version: "5" }, { version: "7" }]);
    expect(versionList([{ version: 14, effective_time: "x" }])).toEqual([{ version: "14", effective_time: "x" }]);
    expect(fmtMs(146195)).toBe("2 min 26 s"); expect(fmtMs(812)).toBe("812 ms"); expect(fmtMs(null)).toBe("—");
  });
  it("parses results.md tables, lists and sections", () => {
    const md = "# T\n\nIntro.\n\n## Retrieval\n\n| A | B |\n|---|---|\n| x | 1 |\n\n## Notes\n\n- one\n  cont\n- two\n";
    const b = parseMarkdown(md);
    expect(b.find((x) => x.kind === "table")).toEqual({ kind: "table", head: ["A", "B"], rows: [["x", "1"]] });
    const s = mdSections(md);
    expect(s.map((x) => x.title)).toEqual(["", "Retrieval", "Notes"]);
    expect(s[2].blocks[0]).toEqual({ kind: "list", items: ["one cont", "two"] });
  });
});

describe("metrics", () => {
  it("joins rows with per-category recall and picks best", () => {
    const evals = { rows: [{ system: "bm25", recall_at_8: 0.5, mrr: 0.4, p50_ms: 15 }, { system: "hybrid", recall_at_8: 0.7, mrr: 0.6, p50_ms: 70 }],
      retrieval: { bm25: { recall_by_cat: { G1: 0.9 } }, hybrid: { recall_by_cat: { G1: 1 } } } };
    const { rows, best } = buildRetrievalRows(evals);
    expect(rows[1]).toMatchObject({ system: "hybrid", recall: 0.7, G1: 1 });
    expect(best.recall).toBe(0.7); expect(best.p50_ms).toBe(15);
  });
  it("falls back to the retrieval block when rows are missing", () => {
    const { rows } = buildRetrievalRows({ retrieval: { dense: { "recall@k": 0.6, mrr: 0.5 } } });
    expect(rows).toEqual([expect.objectContaining({ system: "dense", recall: 0.6, mrr: 0.5 })]);
    expect(buildRetrievalRows(null).rows).toEqual([]);
  });
});

describe("parseSSE", () => {
  it("parses real API events and ignores keep-alive comments", () => {
    expect(parseSSE(": ping - 2026-10-22 13:39:52")).toBeNull();
    expect(parseSSE('event: answer\ndata: {"answer": "x [1].", "abstained": false}')).toEqual({ type: "answer", answer: "x [1].", abstained: false });
    expect(parseSSE("event: citations\ndata: []")).toEqual({ type: "citations", citations: [] });
    const done = parseSSE('event: done\ndata: {"answer": "", "abstained": true, "abstain_reason": "model_not_found", "citations": []}');
    expect(done && done.type === "done" && done.response.abstain_reason).toBe("model_not_found");
  });
});
