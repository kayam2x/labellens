"use client";
import { useEffect, useRef, useState } from "react";
import { ArrowUp, ChevronRight, Square } from "lucide-react";
import { useRouter } from "next/navigation";
import { API_MODE, STATIC, ask, healthStatus } from "@/lib/api";
import type { AskResponse, Citation } from "@/lib/types";
import { AnswerText } from "@/components/answer-text";
import { SourcePanel } from "@/components/source-panel";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { fmtClock, fmtMs, resolveCitation, sectionTitle } from "@/lib/format";

interface Turn {
  id: number; question: string; text: string; streaming: boolean; started: number; gotToken: boolean;
  abstained: boolean; citations: Citation[]; response?: AskResponse; error?: string; stopped?: boolean;
}

const EXAMPLES = API_MODE === "mock" ? [
  "Does warfarin's label list an interaction with fluconazole?",
  "What is the maximum daily dose of Fendraquil?",
] : [
  "What is the recommended dosage of travoprost ophthalmic solution?",
  "How should the memantine hydrochloride dose be adjusted for renal impairment?",
  "What are the contraindications for phenobarbital?",
  "What is the maximum daily dose of Fendraquil?",
];

const DISCLAIMER = "Research prototype. Not medical advice. Not for clinical decisions. Answers come only from FDA labels, with citations.";

const REASONS: Record<string, string> = {
  low_retrieval_score: "No label section matched the question closely enough to answer from.",
  model_not_found: "The retrieved label sections do not contain the answer.",
  unsupported_citations: "Most drafted sentences failed the citation check, so none were shown.",
  section_mismatch: "The question names a specific section, and no passage from that section was cited.",
};

function Abstention({ reason, r }: { reason?: string | null; r?: AskResponse }) {
  return (
    <div className="border-y border-border py-4">
      <p className="font-serif text-[17px] font-semibold">Not found in the labels.</p>
      <p className="mt-1 max-w-prose text-sm text-muted">
        {(reason && REASONS[reason]) ?? "LabelLens declined to answer rather than guess."} Try naming the drug and the label section,
        for example &ldquo;contraindications for phenobarbital&rdquo;.
      </p>
      {r?.retrieved?.length ? <p className="tabular mt-2 text-xs text-muted">Searched {r.retrieved.length} passages; best match score {Math.max(...r.retrieved.map((c) => c.score)).toFixed(2)}.</p> : null}
    </div>
  );
}

function Audit({ r }: { r: AskResponse }) {
  return (
    <details className="group mt-4 text-xs text-muted">
      <summary className="flex cursor-pointer list-none flex-wrap items-center gap-x-1 hover:text-foreground">
        <ChevronRight className="size-3.5 transition-transform group-open:rotate-90" aria-hidden />
        Audit trail
        <span className="tabular font-mono max-sm:basis-full max-sm:pl-[18px] sm:ml-2">{fmtMs(r.latency_ms)} · {r.tokens.prompt + r.tokens.completion} tokens{r.model ? ` · ${r.model}` : ""}</span>
      </summary>
      <div className="mt-2 overflow-x-auto">
        <table className="w-full min-w-[420px] text-left">
          <thead><tr><th className="py-1 pr-3 font-medium">#</th><th className="pr-3 font-medium">Section</th><th className="pr-3 font-medium">Label</th><th className="pr-3 font-medium">Ver</th><th className="text-right font-medium">Score</th></tr></thead>
          <tbody className="text-foreground">
            {(r.retrieved ?? []).map((c, i) => (
              <tr key={i} className="border-t border-border">
                <td className="tabular py-1 pr-3 font-mono">{c.n ?? i + 1}</td><td className="pr-3">{sectionTitle(c.section)}</td>
                <td className="pr-3 font-mono text-muted">{c.set_id.slice(0, 8)}</td><td className="tabular pr-3 font-mono">{String(c.version)}</td>
                <td className="tabular text-right font-mono">{c.score.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {r.raw_answer != null && r.raw_answer !== r.answer && (
        <div className="mt-3"><p className="font-medium text-foreground">Model output before verification</p><p className="mt-1 whitespace-pre-wrap font-mono">{r.raw_answer}</p></div>
      )}
      {!!r.dropped_sentences?.length && <p className="mt-2">Dropped by the verifier: {r.dropped_sentences.length} sentence{r.dropped_sentences.length > 1 ? "s" : ""}.</p>}
      {r.repaired && <p className="mt-2">Citation format was repaired with one retry.</p>}
    </details>
  );
}

function Pending({ t, now, warm }: { t: Turn; now: number; warm: boolean }) {
  const sec = (now - t.started) / 1000;
  return (
    <div className="flex items-center gap-3 text-sm text-muted" role="status">
      <span className="relative flex size-2"><span className="absolute inline-flex size-full animate-ping rounded-full bg-accent opacity-50" /><span className="relative inline-flex size-2 rounded-full bg-accent" /></span>
      <span>{t.gotToken ? "Drafting answer; citations are verified when it finishes" : !warm ? "Warming up: loading models for the first question" : "Retrieving and reranking label sections"}</span>
      <span className="tabular ml-auto font-mono">{fmtClock(sec)}</span>
    </div>
  );
}

function StaticRedirect() {
  const router = useRouter();
  useEffect(() => { router.replace("/architecture/"); }, [router]);
  return null;
}

export default function Page() { return STATIC ? <StaticRedirect /> : <ChatPage />; }

function ChatPage() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [q, setQ] = useState("");
  const [active, setActive] = useState<{ turn: number; n: number } | null>(null);
  const [now, setNow] = useState(Date.now());
  const [warm, setWarm] = useState(true);
  const stopRef = useRef(false);
  const busy = turns.some((t) => t.streaming);
  const scroller = useRef<HTMLDivElement>(null);

  useEffect(() => { if (!busy) return; const h = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(h); }, [busy]);
  useEffect(() => {
    if (API_MODE !== "live") return;
    let stop = false; let h: ReturnType<typeof setTimeout>;
    const poll = async () => {
      const s = await healthStatus(); if (stop) return;
      setWarm(s.warm || !s.up);
      if (s.up && !s.warm) h = setTimeout(poll, 2000);
    };
    poll(); return () => { stop = true; clearTimeout(h); };
  }, []);
  const update = (id: number, patch: Partial<Turn>) => setTurns((ts) => ts.map((t) => (t.id === id ? { ...t, ...patch } : t)));

  async function submit(question: string) {
    question = question.trim(); if (!question || busy) return;
    const id = Date.now(); stopRef.current = false; setQ(""); setNow(id);
    setTurns((ts) => [...ts, { id, question, text: "", streaming: true, started: id, gotToken: false, abstained: false, citations: [] }]);
    let text = ""; let first: Citation | undefined;
    try {
      for await (const ev of ask(question)) {
        if (stopRef.current) { update(id, { stopped: true }); break; }
        if (ev.type === "token") { text += ev.text; update(id, { text, gotToken: true }); }
        else if (ev.type === "answer") { text = ev.answer; update(id, { text, abstained: ev.abstained }); }
        else if (ev.type === "citations") { first = ev.citations[0]; update(id, { citations: ev.citations }); }
        else if (ev.type === "done") { first = ev.response.citations[0] ?? first; update(id, { response: ev.response, abstained: ev.response.abstained, text: ev.response.answer, citations: ev.response.citations }); }
        else if (ev.type === "error") update(id, { error: ev.detail ?? ev.error });
        scroller.current?.scrollTo({ top: scroller.current.scrollHeight });
      }
    } catch (e) { update(id, { error: (e as Error).message }); }
    update(id, { streaming: false });
    if (first) setActive({ turn: id, n: first.n });
  }

  const activeCitation = resolveCitation(turns, active);

  return (
    <div className="flex h-full flex-col lg:grid lg:grid-cols-[minmax(0,1fr)_minmax(0,0.9fr)] lg:grid-rows-[minmax(0,1fr)_auto]">
        <div ref={scroller} className="min-h-0 flex-1 overflow-y-auto border-border lg:col-start-1 lg:row-start-1 lg:border-r">
          <div className="mx-auto max-w-2xl px-4 py-8 sm:px-6">
            {turns.length === 0 && (
              <div className="pt-[6vh]">
                <h1 className="font-serif text-[32px] font-semibold leading-tight tracking-[-0.01em] sm:text-[40px]">Ask the FDA label.</h1>
                <p className="mt-3 max-w-md text-[15px] leading-relaxed text-muted">Every sentence is cited to the exact label section and version. If the labels don&apos;t say it, LabelLens says so instead of guessing.</p>
                <ul className="mt-8 divide-y divide-border border-y border-border">
                  {EXAMPLES.map((e) => (
                    <li key={e}><button type="button" onClick={() => submit(e)} className="group flex w-full items-center justify-between gap-4 py-3 text-left text-[15px] hover:text-accent">{e}<ChevronRight className="size-4 shrink-0 text-muted group-hover:text-accent" aria-hidden /></button></li>
                  ))}
                </ul>
                {API_MODE === "live" && <p className="mt-4 text-xs text-muted">Answers come from a 7B model running locally on CPU, so expect roughly 10 to 20 seconds per question.</p>}
                {!warm && <p role="status" className="mt-2 text-xs text-muted">Warming up the models. The first answer may take about 20 seconds.</p>}
              </div>
            )}
            <div className="space-y-12">
              {turns.map((t) => (
                <article key={t.id}>
                  <h2 className="text-[15px] font-medium">{t.question}</h2>
                  <div className="mt-3">
                    {t.error ? <p className="text-sm text-danger">The request failed: {t.error}. Check that the API is running, then ask again.</p>
                      : t.abstained && !t.streaming ? <Abstention reason={t.response?.abstain_reason} r={t.response} />
                      : !t.streaming && t.stopped ? <p className="text-sm text-muted">Stopped.</p>
                      : t.streaming ? (
                        <div className="space-y-3">
                          <Pending t={t} now={now} warm={warm} />
                          {t.text && <p className="max-h-40 overflow-hidden whitespace-pre-wrap font-mono text-xs leading-relaxed text-muted">{t.text}</p>}
                        </div>
                      )
                      : <AnswerText text={t.text} citations={t.citations} active={active?.turn === t.id ? active.n : null} onCite={(n) => setActive({ turn: t.id, n })} />}
                  </div>
                  {!t.streaming && !t.abstained && t.citations.length > 0 && (
                    <ul className="mt-4 flex flex-col gap-px border-y border-border" aria-label="Sources">
                      {t.citations.map((c) => {
                        const on = active?.turn === t.id && active.n === c.n;
                        return (
                          <li key={c.n}>
                            <button type="button" onClick={() => setActive({ turn: t.id, n: c.n })} aria-pressed={on}
                              className={cn("flex w-full items-baseline gap-3 py-2 text-left text-sm transition-colors", on ? "text-accent" : "text-foreground hover:text-accent")}>
                              <span className="tabular w-6 shrink-0 font-mono text-xs">[{c.n}]</span>
                              <span className="flex-1">{sectionTitle(c.section)}</span>
                              <span className="tabular font-mono text-xs text-muted">v{String(c.version)}</span>
                            </button>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                  {t.response && <Audit r={t.response} />}
                </article>
              ))}
            </div>
          </div>
        </div>
      <aside className={cn("min-h-0 bg-surface max-lg:max-h-[45dvh] max-lg:border-t max-lg:border-border lg:col-start-2 lg:row-span-2 lg:row-start-1", !activeCitation && "max-lg:hidden")} aria-label="Source label section">
        <SourcePanel citation={activeCitation} onClose={() => setActive(null)} />
      </aside>
        <form onSubmit={(e) => { e.preventDefault(); submit(q); }} className="border-t border-border px-4 py-3 sm:px-6 lg:col-start-1 lg:row-start-2 lg:border-r">
          <div className="mx-auto flex max-w-2xl items-end gap-2 rounded-md border border-border bg-surface px-3 py-2 focus-within:border-accent">
            <label htmlFor="q" className="sr-only">Question</label>
            <textarea id="q" rows={1} value={q} onChange={(e) => setQ(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(q); } }}
              placeholder="Ask about dosing, warnings, interactions, or label changes"
              className="max-h-40 min-h-6 flex-1 resize-none bg-transparent py-1 text-[15px] outline-none placeholder:text-muted" />
            {busy
              ? <Button type="button" size="icon" variant="outline" aria-label="Stop" onClick={() => { stopRef.current = true; }}><Square className="size-3.5" /></Button>
              : <Button type="submit" size="icon" aria-label="Ask" disabled={!q.trim()}><ArrowUp className="size-4" /></Button>}
          </div>
          <p className="mx-auto mt-2 max-w-2xl text-center text-xs text-muted">{DISCLAIMER}</p>
        </form>
    </div>
  );
}
