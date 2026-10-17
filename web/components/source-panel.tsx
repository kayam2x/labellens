"use client";
import { useEffect, useRef, useState } from "react";
import { getLabel } from "@/lib/api";
import type { Citation, LabelDoc } from "@/lib/types";
import { Badge } from "@/components/ui/badge";

function Highlighted({ text, span }: { text: string; span: string }) {
  const ref = useRef<HTMLElement>(null);
  useEffect(() => { ref.current?.scrollIntoView({ block: "center", behavior: "smooth" }); }, [span]);
  const i = span ? text.indexOf(span) : -1;
  if (i < 0) return <p className="whitespace-pre-wrap leading-7">{text}</p>;
  return (
    <p className="whitespace-pre-wrap leading-7">
      {text.slice(0, i)}<mark ref={ref}>{span}</mark>{text.slice(i + span.length)}
    </p>
  );
}

export function SourcePanel({ citation }: { citation: Citation | null }) {
  const [doc, setDoc] = useState<LabelDoc | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    if (!citation) return;
    setErr(null);
    getLabel(citation.set_id, citation.version).then(setDoc).catch((e) => { setDoc(null); setErr(String(e.message ?? e)); });
  }, [citation?.set_id, citation?.version]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!citation) return (
    <div className="flex h-full items-center justify-center p-8 text-center text-sm text-muted">
      Select a citation to read the label section it came from.
    </div>
  );
  const section = doc?.sections.find((s) => s.loinc_code === citation.section || s.title.toLowerCase() === citation.section.toLowerCase());
  return (
    <div className="flex h-full flex-col">
      <div className="border-b border-border px-5 py-3">
        <div className="flex items-baseline gap-2">
          <h2 className="text-base font-semibold">{doc?.brand ?? citation.set_id}</h2>
          {doc?.generic && <span className="text-sm text-muted">{doc.generic}</span>}
        </div>
        <div className="mt-1 flex flex-wrap items-center gap-1.5 text-xs text-muted">
          <Badge variant="accent">[{citation.n}] {citation.section}</Badge>
          <Badge className="font-mono">v{citation.version}</Badge>
          {doc?.effective_time && <span className="tabular">effective {doc.effective_time}</span>}
          <span className="font-mono">set_id {citation.set_id}</span>
        </div>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4 text-[15px]">
        {err && <p className="text-sm text-danger">Could not load label: {err}</p>}
        {!err && !doc && <p className="text-sm text-muted">Loading label…</p>}
        {doc && section && <Highlighted text={section.text} span={citation.span} />}
        {doc && !section && (
          <div className="space-y-2 text-sm">
            <p className="text-muted">Section text not found in this version. Cited span:</p>
            <p className="leading-7"><mark>{citation.span}</mark></p>
          </div>
        )}
      </div>
    </div>
  );
}
