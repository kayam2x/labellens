// Pure helpers that adapt real API payloads for display. Covered by lib/format.test.ts.

/** LOINC section codes used by openFDA SPL labels -> human titles. */
export const LOINC: Record<string, string> = {
  "34066-1": "Boxed Warning", "34067-9": "Indications and Usage", "34068-7": "Dosage and Administration",
  "34069-5": "How Supplied", "34070-3": "Contraindications", "34071-1": "Warnings", "34072-5": "General Precautions",
  "34073-7": "Drug Interactions", "34074-3": "Drug/Laboratory Test Interactions", "34075-5": "Laboratory Tests",
  "34076-0": "Information for Patients", "34077-8": "Teratogenic Effects", "34078-6": "Nonteratogenic Effects",
  "34079-4": "Labor and Delivery", "34080-2": "Nursing Mothers", "34081-0": "Pediatric Use", "34082-8": "Geriatric Use",
  "34083-6": "Carcinogenesis, Mutagenesis, Impairment of Fertility", "34084-4": "Adverse Reactions",
  "34085-1": "Controlled Substance", "34086-9": "Abuse", "34087-7": "Dependence", "34088-5": "Overdosage",
  "34089-3": "Description", "34090-1": "Clinical Pharmacology", "34091-9": "Animal Pharmacology and/or Toxicology",
  "34092-7": "Clinical Studies", "34093-5": "References", "42227-9": "Drug Abuse and Dependence", "42228-7": "Pregnancy",
  "42229-5": "SPL Unclassified Section", "42230-3": "Patient Package Insert", "42231-1": "Medication Guide",
  "42232-9": "Precautions", "43678-2": "Dosage Forms and Strengths", "43679-0": "Mechanism of Action",
  "43680-8": "Nonclinical Toxicology", "43681-6": "Pharmacodynamics", "43682-4": "Pharmacokinetics",
  "43683-2": "Recent Major Changes", "43684-0": "Use in Specific Populations", "43685-7": "Warnings and Precautions",
  "44425-7": "Storage and Handling", "49489-8": "Microbiology", "51945-4": "Package Label", "59845-8": "Instructions for Use",
  "66106-6": "Pharmacogenomics", "68498-5": "Patient Medication Information", "77290-5": "Lactation",
  "77291-3": "Females and Males of Reproductive Potential",
};

const LOINC_RE = /^\d{4,5}-\d$/;
/** Citation.section is a LOINC code from the real API, a title from mocks. */
export function sectionTitle(section: string): string {
  return LOINC_RE.test(section) ? LOINC[section] ?? `Section ${section}` : section;
}
export function isLoinc(s: string) { return LOINC_RE.test(s); }

/** openFDA brand fields often repeat ("PHYTONADIONE PHYTONADIONE"). Collapse and title-case. */
export function cleanName(name?: string | null): string {
  if (!name) return "";
  const w = name.trim().split(/\s+/);
  if (w.length % 2 === 0) {
    const h = w.length / 2;
    if (w.slice(0, h).join(" ").toLowerCase() === w.slice(h).join(" ").toLowerCase()) w.splice(h);
  }
  const s = w.join(" ");
  if (s !== s.toUpperCase()) return s;
  return s.toLowerCase().replace(/(^|[\s(/-])([a-z])/g, (_, p, c) => p + c.toUpperCase());
}

/** "20190530" -> "30 May 2019"; ISO dates too; anything else passes through. */
export function fmtDate(t?: string | null): string {
  if (!t) return "";
  const m = String(t).match(/^(\d{4})-?(\d{2})-?(\d{2})/);
  if (!m) return String(t);
  const d = new Date(Date.UTC(+m[1], +m[2] - 1, +m[3]));
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
}

/** Chunks are embedded with a "Drug - Section Title: " header that is not in the section text. */
export function stripChunkHeader(span: string): string {
  const m = span.match(/^[^:\n]{1,200}? - [^:\n]{1,120}?: /);
  return m ? span.slice(m[0].length) : span;
}

const isWordCh = (ch?: string): boolean => !!ch && /[\p{L}\p{N}_]/u.test(ch);
const isDigit = (ch?: string): boolean => !!ch && /\d/.test(ch);
/** True when a cut between s[k-1] and s[k] would split a number: 2|.5, 2.|5, 1|,000. A sentence-ending "2. Next" is not one. */
const cutsNumber = (s: string, k: number): boolean =>
  (isDigit(s[k - 1]) && /[.,]/.test(s[k] ?? "") && isDigit(s[k + 1])) ||
  (/[.,]/.test(s[k - 1] ?? "") && isDigit(s[k]) && isDigit(s[k - 2]));

/** Shortest prefix the fallback may highlight. 40, not 12: short phrases repeat in long labels (spec rule 3). */
const MIN_PREFIX = 40;

/** Locate a cited span inside section text, tolerant to whitespace and the chunk header. */
export function locateSpan(text: string, span: string): { start: number; end: number } | null {
  if (!span || !text) return null;
  const candidates = [span, stripChunkHeader(span)];
  for (const c of candidates) {
    const i = text.indexOf(c);
    if (i >= 0 && c.length) return { start: i, end: i + c.length };
  }
  // whitespace-insensitive match: build normalized text with an index map back to the original
  const map: number[] = []; let norm = "";
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (/\s/.test(ch)) { if (norm.endsWith(" ") || !norm) continue; norm += " "; map.push(i); }
    else { norm += ch.toLowerCase(); map.push(i); }
  }
  const at = (j: number, len: number) => ({ start: map[j], end: map[j + len - 1] + 1 });
  for (const c of candidates) {
    const n = c.replace(/\s+/g, " ").trim().toLowerCase();
    if (n.length >= 12) {
      const j = norm.indexOf(n);
      if (j >= 0) return at(j, n.length);
    }
  }
  // prefix fallback: never highlight past the cited text. Use whole words of the span only, and only where the
  // label also ends a word, so "hypo|tension" can't light up "hypothyroidism".
  for (const c of candidates) {
    const n = c.replace(/\s+/g, " ").trim().toLowerCase();
    if (n.length <= 80) continue;
    let k = 80;
    while (k >= MIN_PREFIX) {
      while (k > 0 && ((isWordCh(n[k - 1]) && isWordCh(n[k])) || cutsNumber(n, k))) k--;   // back off to a whole-word (and whole-number) end in the span
      const p = n.slice(0, k).trimEnd();
      if (p.length < MIN_PREFIX) break;
      for (let j = norm.indexOf(p); j >= 0; j = norm.indexOf(p, j + 1)) {
        const e = j + p.length;
        if ((!isWordCh(p[p.length - 1]) || !isWordCh(norm[e])) && !cutsNumber(norm, e)) return at(j, p.length);
      }
      k = p.length - 1;   // the label continues this word everywhere: drop it and try one word shorter
    }
  }
  return null;
}

/** True when a loaded label is the exact label version a citation points at. */
export function docMatchesCitation<D extends { set_id: string; version: string | number }>(
  doc: D | null | undefined,
  c: { set_id: string; version: string | number },
): doc is D {
  return !!doc && doc.set_id === c.set_id && String(doc.version) === String(c.version);
}

/** The label section a citation points at. Only from the doc of the same set_id and version (a stale doc from the previous
 *  chip is never used); when a label has several sections with that code or title, the one that contains the cited span. */
export function pickSection<S extends { loinc_code: string; title: string; text: string }>(
  doc: { set_id: string; version: string | number; sections: S[] } | null | undefined,
  c: { set_id: string; version: string | number; section: string; span: string },
): S | null {
  if (!docMatchesCitation(doc, c)) return null;
  const want = c.section.toLowerCase();
  const same = doc.sections.filter((s) => s.loinc_code === c.section || s.title.toLowerCase() === want);
  return same.find((s) => locateSpan(s.text, c.span)) ?? same[0] ?? null;
}

/** Normalize diff `versions` (string[] from the API, objects from mocks). */
export function versionList(v: unknown): { version: string; effective_time?: string }[] {
  if (!Array.isArray(v)) return [];
  return v.map((x) => typeof x === "object" && x ? { version: String((x as any).version), effective_time: (x as any).effective_time } : { version: String(x) });
}

export function fmtMs(ms?: number | null): string {
  if (ms == null || !Number.isFinite(ms)) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(1)} s`;
  return `${Math.floor(ms / 60000)} min ${Math.round((ms % 60000) / 1000)} s`;
}
/** The one rounding rule for every percentage in web/: round to `d` decimals (0 or 1), and send an exact tie to the
 *  even digit. evals/results.md and the README are written by Python, which does this (81.25 -> 81.2); JavaScript's
 *  toFixed rounds the same tie up (81.3), so pages using it would disagree with the files the numbers come from. */
export function fixedHalfEven(x: number, d: 0 | 1 = 1): string {
  const tie = Number.isInteger(x * 2 ** (d + 1)) && !Number.isInteger(x * 2 ** d);   // exactly representable ties only
  if (!tie) return x.toFixed(d);
  const t = x * 10 ** d, lo = Math.floor(t);
  return ((lo % 2 === 0 ? lo : lo + 1) / 10 ** d).toFixed(d);
}
export function fmtPct(v?: number | null, digits: 0 | 1 = 0): string {
  return v == null || !Number.isFinite(v) ? "—" : `${fixedHalfEven(v * 100, digits)}%`;
}
export function fmtClock(sec: number): string {
  return `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, "0")}`;
}

/** Minimal markdown block parser for evals/results.md (headings, tables, lists, paragraphs). */
export type MdBlock =
  | { kind: "h"; level: number; text: string }
  | { kind: "table"; head: string[]; rows: string[][] }
  | { kind: "list"; items: string[] }
  | { kind: "p"; text: string };
export function parseMarkdown(md: string): MdBlock[] {
  const lines = md.split(/\r?\n/); const out: MdBlock[] = []; let i = 0;
  const cells = (l: string) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
  while (i < lines.length) {
    const l = lines[i];
    if (!l.trim()) { i++; continue; }
    const h = l.match(/^(#{1,6})\s+(.*)/);
    if (h) { out.push({ kind: "h", level: h[1].length, text: h[2] }); i++; continue; }
    if (l.trim().startsWith("|") && lines[i + 1]?.match(/^\s*\|?\s*:?-{3,}/)) {
      const head = cells(l); const rows: string[][] = []; i += 2;
      while (i < lines.length && lines[i].trim().startsWith("|")) rows.push(cells(lines[i++]));
      out.push({ kind: "table", head, rows }); continue;
    }
    if (/^\s*[-*]\s+/.test(l)) {
      const items: string[] = [];
      while (i < lines.length && lines[i].trim()) {
        if (/^\s*[-*]\s+/.test(lines[i])) items.push(lines[i].replace(/^\s*[-*]\s+/, ""));
        else items[items.length - 1] += " " + lines[i].trim();
        i++;
      }
      out.push({ kind: "list", items }); continue;
    }
    const para: string[] = [];
    while (i < lines.length && lines[i].trim() && !/^(#|\||\s*[-*]\s)/.test(lines[i])) para.push(lines[i++].trim());
    out.push({ kind: "p", text: para.join(" ") });
  }
  return out;
}

/** Split markdown into ## sections keyed by heading text. */
export function mdSections(md: string): { title: string; blocks: MdBlock[] }[] {
  const res: { title: string; blocks: MdBlock[] }[] = [];
  for (const b of parseMarkdown(md)) {
    if (b.kind === "h" && b.level <= 2) { if (b.level === 2) res.push({ title: b.text, blocks: [] }); continue; }
    if (!res.length) res.push({ title: "", blocks: [] });
    res[res.length - 1].blocks.push(b);
  }
  return res;
}

/** The citation the source panel shows: looked up by answer (turn) id AND n, so two answers that both cite [1] never collide. */
export function resolveCitation<C extends { n: number }>(
  turns: { id: number; citations: C[] }[], active: { turn: number; n: number } | null,
): C | null {
  if (!active) return null;
  return turns.find((t) => t.id === active.turn)?.citations.find((c) => c.n === active.n) ?? null;
}

/** Which citation chips to show for one run like [1][2][3][4][5]. Runs of 3 or more collapse to the first two plus
 *  "+N"; the active chip is never hidden, and an expanded run shows everything. Only display: nothing is removed. */
export function collapseChips(nums: number[], active: number | null | undefined, expanded: boolean): { shown: number[]; hidden: number } {
  const KEEP = 2;
  if (expanded || nums.length <= KEEP + 1) return { shown: nums, hidden: 0 };
  const shown = nums.filter((n, i) => i < KEEP || n === active);
  return { shown, hidden: nums.length - shown.length };
}
