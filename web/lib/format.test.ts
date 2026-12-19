import { describe, expect, it } from "vitest";
import { cleanName, docMatchesCitation, fmtDate, fmtMs, locateSpan, mdSections, parseMarkdown, pickSection, sectionTitle, stripChunkHeader, versionList } from "./format";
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

describe("locateSpan prefix fallback", () => {
  it("never ends a prefix-fallback highlight mid-word", () => {
    const text = "lisinopril ".repeat(10) + "end.";
    const span = "lisinopril ".repeat(7) + "lisinopril zzz tail not in section";
    const loc = locateSpan(text, span)!;
    expect(loc).not.toBeNull();
    // span is cut mid-word at char 80: back off to the 7 whole words the span really contains
    expect(text.slice(loc.start, loc.end)).toBe("lisinopril ".repeat(7).trimEnd());
  });

  it("does not run into the next word when the 80-char prefix ends on a space", () => {
    const x = "x".repeat(79);
    const text = x + " alpha beta gamma.";
    const span = x + " omega delta, not in the section";
    const loc = locateSpan(text, span)!;
    expect(loc).not.toBeNull();
    expect(text.slice(loc.start, loc.end)).toBe(x);
  });

  it("does not finish a cut word with a different label word (hypo|tension vs hypothyroidism)", () => {
    const base = "x".repeat(75) + " ";
    const text = base + "hypothyroidism noted.";
    const span = base + "hypotension risk increases with dose";
    const loc = locateSpan(text, span)!;
    expect(loc).not.toBeNull();
    expect(text.slice(loc.start, loc.end)).toBe("x".repeat(75));
  });

  it("stops at the closing quote instead of running into /anaphylaxis", () => {
    const base = "x".repeat(66) + ' "angioedema"';
    const text = base + "/anaphylaxis may occur.";
    const span = base + " omega delta, not in the section";
    const loc = locateSpan(text, span)!;
    expect(loc).not.toBeNull();
    expect(text.slice(loc.start, loc.end)).toBe(base);
  });

  it("rejects a prefix whose last word continues in the label (renal vs renally)", () => {
    const base = "x".repeat(74) + " ";
    const text = base + "renally impaired patients.";
    const span = base + "renal function should be checked first";
    const loc = locateSpan(text, span)!;
    expect(loc).not.toBeNull();
    expect(text.slice(loc.start, loc.end)).toBe("x".repeat(74));
  });

  it("rejects a short repeated phrase under 40 chars as a prefix (falls back to could-not-be-aligned)", () => {
    const text = "Take with food. Do not crush. Take with food if stomach upset occurs.";
    const span = "take with food in the morning and avoid grapefruit juice while on this medication regimen";
    expect(locateSpan(text, span)).toBeNull();
  });

  it("accepts a whole-word prefix of exactly 40 chars and rejects 39", () => {
    const tail = " omega delta, not anywhere in the section at all here";
    const x40 = "x".repeat(40);
    const loc = locateSpan(x40 + " alpha.", x40 + tail + tail)!;
    expect(loc).not.toBeNull();
    expect(loc.end - loc.start).toBe(40);
    const x39 = "x".repeat(39);
    expect(locateSpan(x39 + " alpha.", x39 + tail + tail)).toBeNull();
  });

  it("keeps full-span matches shorter than 40 chars unchanged", () => {
    const text = "Take with food. Do not crush.";
    const loc = locateSpan(text, "with food")!;
    expect(text.slice(loc.start, loc.end)).toBe("with food");
    const ws = "alpha   beta\ngamma delta";
    const loc2 = locateSpan(ws, "alpha beta gamma delta")!;
    expect(ws.slice(loc2.start, loc2.end)).toBe(ws);
  });
});

describe("locateSpan prefix fallback never cuts a number", () => {
  const tail = " not anywhere in the section at all";
  it("backs off when the 80-char prefix ends on 2 of 2.5", () => {
    const x = "x".repeat(73);
    const text = x + " dose 2.5 mg daily.";
    const loc = locateSpan(text, x + " dose 2.5 mg" + tail)!;   // span has 2.5 too, but is not whole in the label
    expect(loc).not.toBeNull();
    expect(text.slice(loc.start, loc.end)).toBe(x + " dose");
    const loc2 = locateSpan(text, x + " dose 2" + ".5 mg, plus" + tail)!;
    expect(text.slice(loc2.start, loc2.end)).toBe(x + " dose");
  });
  it("backs off when the prefix ends on the point of 0.5", () => {
    const x = "x".repeat(72);
    const text = x + " dose 0.5 mg daily.";
    const loc = locateSpan(text, x + " dose 0." + "5 mg, plus" + tail)!;
    expect(text.slice(loc.start, loc.end)).toBe(x + " dose");
  });
  it("rejects a label match that continues into a decimal (span says 2, label says 2.5)", () => {
    const x = "x".repeat(73);
    const text = x + " dose 2.5 mg daily.";
    const loc = locateSpan(text, x + " dose 2 mg, plus" + tail)!;
    expect(text.slice(loc.start, loc.end)).toBe(x + " dose");
  });
  it("rejects a label match that stops before a decimal in the span (label says 2, span says 2.5)", () => {
    const x73 = "x".repeat(73);
    const text = x73 + " dose 2 mg daily.";
    const loc = locateSpan(text, x73 + " dose 2.5 mg, plus" + tail)!;
    expect(text.slice(loc.start, loc.end)).toBe(x73 + " dose");
  });
  it("does not split a thousands separator (1,000)", () => {
    const x = "x".repeat(72);
    const text = x + " dose 1,000 mg daily.";
    const loc = locateSpan(text, x + " dose 1" + ",000 mg, plus" + tail)!;
    expect(text.slice(loc.start, loc.end)).toBe(x + " dose");
  });
  it("still ends before a sentence-ending period (2. Next)", () => {
    const x = "x".repeat(73);
    const text = x + " dose 2. Next sentence.";
    const loc = locateSpan(text, x + " dose 2. Then more" + tail)!;
    expect(text.slice(loc.start, loc.end)).toBe(x + " dose 2");
  });
});

describe("pickSection (chip opens the exact cited label section)", () => {
  const sec = (loinc_code: string, title: string, text: string) => ({ loinc_code, title, text });
  const doc = (over: object = {}) => ({ set_id: "A", version: 14, sections: [
    sec("34073-7", "Drug Interactions", "first interactions block"),
    sec("34073-7", "Drug Interactions", "second block: Fluconazole raises INR a lot."),
    sec("34066-1", "Boxed Warning", "bleeding"),
  ], ...over });
  const cite = (over: object = {}) => ({ set_id: "A", version: 14 as string | number, section: "34073-7", span: "Fluconazole raises INR a lot.", ...over });

  it("returns null for a stale doc of another label or another version", () => {
    expect(pickSection(doc({ set_id: "B" }), cite())).toBeNull();
    expect(pickSection(doc({ version: 12 }), cite())).toBeNull();
    expect(pickSection(null, cite())).toBeNull();
  });
  it("treats version 14 and '14' as the same", () => {
    expect(pickSection(doc(), cite({ version: "14" }))).not.toBeNull();
  });
  it("prefers the section with the same code that actually contains the cited span", () => {
    expect(pickSection(doc(), cite())!.text).toContain("second block");
  });
  it("falls back to the first section with that code when the span is in none", () => {
    expect(pickSection(doc(), cite({ span: "not here at all anywhere" }))!.text).toBe("first interactions block");
  });
  it("matches a title citation case-insensitively and returns null when absent", () => {
    expect(pickSection(doc(), cite({ section: "boxed warning", span: "bleeding" }))!.loinc_code).toBe("34066-1");
    expect(pickSection(doc(), cite({ section: "34090-1" }))).toBeNull();
  });
});

describe("docMatchesCitation (source panel shows the Cited span fallback on a mismatch)", () => {
  const c = { set_id: "A", version: 14 as string | number };
  it("is true only for the same set_id and version, 14 and '14' alike", () => {
    expect(docMatchesCitation({ set_id: "A", version: 14 }, c)).toBe(true);
    expect(docMatchesCitation({ set_id: "A", version: "14" }, c)).toBe(true);
  });
  it("is false for another set_id or version, so the panel renders the fallback instead of going blank", () => {
    expect(docMatchesCitation({ set_id: "B", version: 14 }, c)).toBe(false);
    expect(docMatchesCitation({ set_id: "A", version: 12 }, c)).toBe(false);
    expect(docMatchesCitation(null, c)).toBe(false);
  });
  it("treats an empty citation version as a mismatch against a loaded numbered version", () => {
    expect(docMatchesCitation({ set_id: "A", version: 14 }, { set_id: "A", version: "" })).toBe(false);
    expect(docMatchesCitation({ set_id: "A", version: "" }, { set_id: "A", version: 14 })).toBe(false);
  });
});
