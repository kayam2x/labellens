"use client";
import { Suspense, useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import { DEMO_SET_ID, getDiff } from "@/lib/api";
import type { DiffResponse, DiffSection } from "@/lib/types";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

function Ops({ s }: { s: DiffSection }) {
  return (
    <p className="leading-7">
      {s.ops.map((o, i) => o.op === "equal" ? <span key={i}>{o.to}</span> : (
        <span key={i}>
          {o.from && <del className="rounded-sm bg-del text-danger decoration-danger/60">{o.from}</del>}
          {o.to && <ins className="rounded-sm bg-ins text-ok no-underline">{o.to}</ins>}
        </span>
      ))}
    </p>
  );
}

function DiffView() {
  const params = useSearchParams();
  const [setId, setSetId] = useState(params.get("set_id") ?? DEMO_SET_ID);
  const [data, setData] = useState<DiffResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const load = (id: string) => { setErr(null); setData(null); getDiff(id, params.get("from") ?? undefined, params.get("to") ?? undefined).then(setData).catch((e) => setErr(e.message)); };
  useEffect(() => { load(setId); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const date = (v: string | number) => data?.versions?.find((x) => String(x.version) === String(v))?.effective_time;

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-3xl px-5 py-8">
        <h1 className="text-2xl font-semibold tracking-tight">Label changes</h1>
        <form className="mt-4 flex gap-2" onSubmit={(e) => { e.preventDefault(); load(setId); }}>
          <label htmlFor="sid" className="sr-only">set_id</label>
          <input id="sid" value={setId} onChange={(e) => setSetId(e.target.value)} className="h-9 flex-1 rounded-md border border-border bg-surface px-3 font-mono text-sm outline-none focus:border-accent" placeholder="set_id" />
          <Button type="submit" variant="outline">Compare</Button>
        </form>
        {err && <p className="mt-6 text-sm text-danger">{err}</p>}
        {!data && !err && <p className="mt-6 text-sm text-muted">Loading diff…</p>}
        {data && (
          <>
            <p className="mt-6 text-sm text-muted">
              <span className="font-mono text-foreground">v{data.from}</span>{date(data.from) && ` (${date(data.from)})`} → <span className="font-mono text-foreground">v{data.to}</span>{date(data.to) && ` (${date(data.to)})`} · {data.sections.length} changed section{data.sections.length === 1 ? "" : "s"}
            </p>
            {data.sections.length === 0 && <p className="mt-6 rounded-md bg-surface p-4 text-sm">No section changes between these versions.</p>}
            <div className="mt-6 space-y-8">
              {data.sections.map((s) => (
                <section key={s.loinc_code}>
                  <div className="flex items-center gap-2">
                    <h2 className="font-semibold">{s.title}</h2>
                    <Badge variant={s.status === "added" ? "ok" : s.status === "removed" ? "danger" : "default"}>{s.status}</Badge>
                    <span className="ml-auto font-mono text-xs text-muted">LOINC {s.loinc_code}</span>
                  </div>
                  <div className="mt-2 rounded-md bg-surface px-4 py-3 text-[15px]"><Ops s={s} /></div>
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
