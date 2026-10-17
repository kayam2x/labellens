"use client";
import { useRef, useState } from "react";
import { ArrowUp, ChevronRight, CircleSlash, Square } from "lucide-react";
import { ask } from "@/lib/api";
import type { AskResponse, Citation } from "@/lib/types";
import { AnswerText } from "@/components/answer-text";
import { SourcePanel } from "@/components/source-panel";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

interface Turn { id: number; question: string; text: string; streaming: boolean; abstained: boolean; citations: Citation[]; response?: AskResponse; error?: string; }

const EXAMPLES = [
  "Does warfarin's label list an interaction with fluconazole?",
  "Max daily dose of metformin when eGFR is 30–45?",
  "Which statins mention myopathy in Warnings and Precautions?",
];

const REASONS: Record<string, string> = {
  low_retrieval_score: "No label section matched the question closely enough.",
  model_not_found: "The retrieved sections don't contain the answer.",
  unsupported_citations: "Too many sentences failed the citation check.",
};

function Abstention({ reason }: { reason?: string | null }) {
  return (
    <div className="flex gap-3 rounded-md bg-surface px-4 py-3">
      <CircleSlash className="mt-0.5 size-4 shrink-0 text-muted" aria-hidden />
      <div className="text-sm">
        <p className="font-medium">Not found in the labels.</p>
        <p className="mt-0.5 text-muted">{(reason && REASONS[reason]) ?? "LabelLens declined to answer rather than guess."} Try naming the drug and the label section.</p>
      </div>
    </div>
  );
}

function Audit({ r }: { r: AskResponse }) {
  return (
    <details className="group mt-3 text-xs text-muted">
      <summary className="flex cursor-pointer list-none items-center gap-1 hover:text-foreground">
        <ChevronRight className="size-3.5 transition-transform group-open:rotate-90" aria-hidden />
        Audit trail
        <span className="tabular ml-2 font-mono">{r.latency_ms} ms · {r.tokens.prompt}+{r.tokens.completion} tok{r.model ? ` · ${r.model}` : ""}</span>
      </summary>
      <table className="mt-2 w-full text-left">
        <thead><tr className="text-muted"><th className="py-1 pr-3 font-medium">#</th><th className="pr-3 font-medium">Section</th><th className="pr-3 font-medium">Ver</th><th className="text-right font-medium">Score</th></tr></thead>
        <tbody className="font-mono text-foreground">
          {(r.retrieved ?? []).map((c, i) => (
            <tr key={i} className="border-t border-border"><td className="py-1 pr-3">{c.n ?? i + 1}</td><td className="pr-3 font-sans">{c.section}</td><td className="pr-3">v{c.version}</td><td className="tabular text-right">{c.score.toFixed(3)}</td></tr>
          ))}
        </tbody>
      </table>
      {!!r.dropped_sentences?.length && <p className="mt-2">Dropped by verifier: {r.dropped_sentences.length} sentence(s).</p>}
    </details>
  );
}

export default function ChatPage() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [q, setQ] = useState("");
  const [active, setActive] = useState<{ turn: number; n: number } | null>(null);
  const stopRef = useRef(false);
  const busy = turns.some((t) => t.streaming);
  const scroller = useRef<HTMLDivElement>(null);

  const update = (id: number, patch: Partial<Turn>) => setTurns((ts) => ts.map((t) => (t.id === id ? { ...t, ...patch } : t)));

  async function submit(question: string) {
    question = question.trim(); if (!question || busy) return;
    const id = Date.now(); stopRef.current = false; setQ("");
    setTurns((ts) => [...ts, { id, question, text: "", streaming: true, abstained: false, citations: [] }]);
    let text = "";
    try {
      for await (const ev of ask(question)) {
        if (stopRef.current) break;
        if (ev.type === "token") { text += ev.text; update(id, { text }); }
        else if (ev.type === "answer") { text = ev.answer; update(id, { text, abstained: ev.abstained }); }
        else if (ev.type === "citations") update(id, { citations: ev.citations });
        else if (ev.type === "done") update(id, { response: ev.response, abstained: ev.response.abstained, text: ev.response.answer, citations: ev.response.citations });
        else if (ev.type === "error") update(id, { error: ev.detail ?? ev.error });
        scroller.current?.scrollTo({ top: scroller.current.scrollHeight });
      }
    } catch (e) { update(id, { error: (e as Error).message }); }
    update(id, { streaming: false });
    setTurns((ts) => { const t = ts.find((x) => x.id === id); if (t && t.citations[0]) setActive({ turn: id, n: t.citations[0].n }); return ts; });
  }

  const activeCitation = active ? turns.find((t) => t.id === active.turn)?.citations.find((c) => c.n === active.n) ?? null : null;

  return (
    <div className="flex h-full flex-col lg:grid lg:grid-cols-[minmax(0,1fr)_minmax(0,0.85fr)]">
      <section className="flex min-h-0 flex-1 flex-col border-border lg:border-r">
        <div ref={scroller} className="min-h-0 flex-1 overflow-y-auto">
          <div className="mx-auto max-w-2xl px-5 py-8">
            {turns.length === 0 && (
              <div className="pt-[8vh]">
                <h1 className="text-2xl font-semibold tracking-tight">Ask the FDA label.</h1>
                <p className="mt-2 max-w-md text-muted">Every sentence is cited to the exact section and version. If the labels don&apos;t say it, LabelLens says so.</p>
                <ul className="mt-8 divide-y divide-border border-y border-border">
                  {EXAMPLES.map((e) => (
                    <li key={e}><button type="button" onClick={() => submit(e)} className="flex w-full items-center justify-between py-3 text-left text-sm hover:text-accent">{e}<ChevronRight className="size-4 text-muted" aria-hidden /></button></li>
                  ))}
                </ul>
              </div>
            )}
            <div className="space-y-10">
              {turns.map((t) => (
                <article key={t.id}>
                  <h2 className="font-medium">{t.question}</h2>
                  <div className="mt-3">
                    {t.error ? <p className="text-sm text-danger">Request failed: {t.error}</p>
                      : t.abstained && !t.streaming ? <Abstention reason={t.response?.abstain_reason} />
                      : t.text ? <div className={cn(t.streaming && "text-muted")}><AnswerText text={t.text} citations={t.citations} active={active?.turn === t.id ? active.n : null} onCite={(n) => setActive({ turn: t.id, n })} /></div>
                      : <p className="text-sm text-muted">Searching labels…</p>}
                  </div>
                  {!t.streaming && t.citations.length > 0 && (
                    <div className="mt-3 flex flex-wrap gap-1.5">
                      {t.citations.map((c) => (
                        <button key={c.n} type="button" onClick={() => setActive({ turn: t.id, n: c.n })}
                          className={cn("rounded border px-2 py-1 text-xs transition-colors", active?.turn === t.id && active.n === c.n ? "border-accent text-accent" : "border-border text-muted hover:text-foreground")}>
                          <span className="font-mono">[{c.n}]</span> {c.section} <span className="font-mono">v{c.version}</span>
                        </button>
                      ))}
                    </div>
                  )}
                  {t.response && <Audit r={t.response} />}
                </article>
              ))}
            </div>
          </div>
        </div>
        <form onSubmit={(e) => { e.preventDefault(); submit(q); }} className="border-t border-border p-3">
          <div className="mx-auto flex max-w-2xl items-end gap-2 rounded-lg border border-border bg-surface px-3 py-2 focus-within:border-accent">
            <label htmlFor="q" className="sr-only">Question</label>
            <textarea id="q" rows={1} value={q} onChange={(e) => setQ(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(q); } }}
              placeholder="Ask about a drug's warnings, dosing, interactions, or label changes"
              className="max-h-40 min-h-6 flex-1 resize-none bg-transparent py-1 text-[15px] outline-none placeholder:text-muted" />
            {busy
              ? <Button type="button" size="icon" variant="outline" aria-label="Stop" onClick={() => { stopRef.current = true; }}><Square className="size-3.5" /></Button>
              : <Button type="submit" size="icon" aria-label="Ask" disabled={!q.trim()}><ArrowUp className="size-4" /></Button>}
          </div>
        </form>
      </section>
      <aside className={cn("min-h-0 bg-surface max-lg:max-h-[45vh] max-lg:border-t max-lg:border-border", !activeCitation && "max-lg:hidden")} aria-label="Source label section">
        <SourcePanel citation={activeCitation} />
      </aside>
    </div>
  );
}
