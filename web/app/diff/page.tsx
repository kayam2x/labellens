"use client";
import { Suspense, useEffect, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { DEMO_SET_ID, DIFF_EXAMPLES, getDiff, getLabel } from "@/lib/api";
import type { DiffResponse, DiffSection, LabelDoc } from "@/lib/types";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cleanName, fmtDate, versionList } from "@/lib/format";
import { cn } from "@/lib/utils";

function Ops({ s }: { s: DiffSection }) {
  if (s.status !== "changed") {
    const text = s.ops.map((o) => (s.status === "removed" ? o.from : o.to) || o.to || o.from).join(" ");
    return <p className={cn("prose-label whitespace-pre-wrap", s.status === "removed" && "text-muted line-through decoration-danger/50")}>{text}</p>;
  }
  return (
    <p className="prose-label whitespace-pre-wrap">
      {s.ops.map((o, i) => o.op === "equal" ? <span key={i}>{o.to}</span> : (
        <span key={i}>
          {o.from && <del className="rounded-[2px] bg-del px-[1px] [box-decoration-break:clone] text-danger decoration-danger/60">{o.from}</del>}
          {o.from && o.to && " "}
          {o.to && <ins className="rounded-[2px] bg-ins px-[1px] [box-decoration-break:clone] text-ok no-underline">{o.to}</ins>}
        </span>
      ))}
    </p>
  );
}

function DiffView() {
  const params = useSearchParams(); const router = useRouter();
  const initial = params.get("set_id") ?? DEMO_SET_ID;
  const [setId, setSetId] = useState(initial);
  const [data, setData] = useState<DiffResponse | null>(null);
  const [label, setLabel] = useState<LabelDoc | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const load = (id: string, from?: string, to?: string) => {
    id = id.trim(); setErr(null); setData(null); setLabel(null); setSetId(id);
    getDiff(id, from, to).then(setData).catch((e) => setErr(e.message));
    getLabel(id).then(setLabel).catch(() => {});
  };
  useEffect(() => { load(initial, params.get("from") ?? undefined, params.get("to") ?? undefined); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const go = (id: string) => { router.replace(`/diff?set_id=${encodeURIComponent(id)}`); load(id); };

  const dates = new Map<string, string>((label?.versions ?? []).map((v) => [String(v.version), v.effective_time]));
  for (const v of versionList(data?.versions)) if (v.effective_time && !dates.has(v.version)) dates.set(v.version, v.effective_time);
  const ver = (v: string | number) => (
    <span><span className="tabular font-mono text-foreground">v{String(v)}</span>{dates.get(String(v)) && <span className="text-muted"> · {fmtDate(dates.get(String(v)))}</span>}</span>
  );
  const name = cleanName(label?.brand) || cleanName(label?.generic);

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-3xl px-4 py-8 sm:px-6">
        <h1 className="font-serif text-[32px] font-semibold leading-tight tracking-[-0.01em]">Label changes</h1>
        <p className="mt-2 max-w-prose text-[15px] text-muted">Word-level changes between two stored versions of one label, section by section.</p>
        <form className="mt-6 flex gap-2" onSubmit={(e) => { e.preventDefault(); go(setId); }}>
          <label htmlFor="sid" className="sr-only">Label set_id</label>
          <input id="sid" value={setId} onChange={(e) => setSetId(e.target.value)} spellCheck={false}
            className="h-9 min-w-0 flex-1 rounded-md border border-border bg-surface px-3 font-mono text-[13px] outline-none focus:border-accent" placeholder="set_id" />
          <Button type="submit" variant="outline">Compare</Button>
        </form>
        <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-sm">
          <span className="text-muted">Examples:</span>
          {DIFF_EXAMPLES.map((x) => (
            <button key={x.set_id} type="button" onClick={() => go(x.set_id)}
              className={cn("underline decoration-border underline-offset-4 hover:text-accent hover:decoration-accent", x.set_id === data?.set_id && "text-accent decoration-accent")}>{x.name}</button>
          ))}
        </div>

        {err && <p className="mt-8 text-sm text-danger">Could not load the diff: {err}.</p>}
        {!data && !err && <p className="mt-8 text-sm text-muted">Loading diff…</p>}
        {data && (
          <>
            <div className="mt-10 border-b border-border pb-4">
              <h2 className="font-serif text-2xl font-semibold">{name || data.set_id}</h2>
              <p className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm">
                {ver(data.from)} <span className="text-muted" aria-label="to">→</span> {ver(data.to)}
                <span className="text-muted">· {data.sections.length} changed section{data.sections.length === 1 ? "" : "s"}</span>
              </p>
              {versionList(data.versions).length > 2 && (
                <p className="mt-2 text-xs text-muted">Stored versions: {versionList(data.versions).map((v) => (
                  <button key={v.version} type="button" className="tabular mr-2 font-mono underline decoration-border underline-offset-4 hover:text-accent"
                    onClick={() => { const vs = versionList(data.versions).map((x) => x.version); const i = vs.indexOf(v.version); if (i > 0) load(data.set_id, vs[i - 1], v.version); }}>
                    v{v.version}</button>))}
                </p>
              )}
            </div>
            {data.sections.length === 0 && <p className="mt-6 text-sm text-muted">No section text changed between these versions.</p>}
            <div className="divide-y divide-border">
              {data.sections.map((s) => (
                <section key={s.loinc_code} className="py-8">
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                    <h3 className="font-serif text-lg font-semibold">{s.title}</h3>
                    <Badge variant={s.status === "added" ? "ok" : s.status === "removed" ? "danger" : "default"}>{s.status}</Badge>
                    <span className="tabular ml-auto font-mono text-xs text-muted">LOINC {s.loinc_code}</span>
                  </div>
                  <div className="mt-3"><Ops s={s} /></div>
                </section>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
}

export default function DiffPage() { return <Suspense><DiffView /></Suspense>; }
