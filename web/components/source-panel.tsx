"use client";
import { useEffect, useRef, useState } from "react";
import { getLabel } from "@/lib/api";
import type { Citation, LabelDoc } from "@/lib/types";
import { cleanName, docMatchesCitation, fmtDate, locateSpan, pickSection, sectionTitle, stripChunkHeader } from "@/lib/format";

function Highlighted({ text, span }: { text: string; span: string }) {
  const ref = useRef<HTMLElement>(null);
  const loc = locateSpan(text, span);
  useEffect(() => { ref.current?.scrollIntoView({ block: "center", behavior: "smooth" }); }, [span, text]);
  if (!loc) return (
    <>
      <p className="mb-4 text-sm text-muted">The cited sentence could not be aligned to this section&apos;s text. Cited span:</p>
      <p className="prose-label"><mark>{stripChunkHeader(span)}</mark></p>
      <hr className="my-6 border-border" />
      <p className="prose-label whitespace-pre-wrap">{text}</p>
    </>
  );
  return (
    <p className="prose-label whitespace-pre-wrap">
      {text.slice(0, loc.start)}<mark ref={ref}>{text.slice(loc.start, loc.end)}</mark>{text.slice(loc.end)}
    </p>
  );
}

export function SourcePanel({ citation, onClose }: { citation: Citation | null; onClose?: () => void }) {
  const [doc, setDoc] = useState<LabelDoc | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    if (!citation) return;
    let live = true;   // a slow answer for an earlier chip must not replace the label of the chip clicked last
    setErr(null); setDoc(null);
    getLabel(citation.set_id, citation.version).then((d) => { if (live) setDoc(d); }).catch((e) => { if (live) setErr(String(e.message ?? e)); });
    return () => { live = false; };
  }, [citation?.set_id, citation?.version]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!citation) return (
    <div className="flex h-full items-center justify-center p-8">
      <p className="max-w-xs text-center text-sm text-muted">Pick a citation number in an answer to open the label section it came from, with the supporting sentence highlighted.</p>
    </div>
  );
  const title = sectionTitle(citation.section);
  const section = pickSection(doc, citation);
  const docMatches = docMatchesCitation(doc, citation);
  const name = cleanName(doc?.brand) || cleanName(doc?.generic);
  const generic = cleanName(doc?.generic);
  return (
    <div className="flex h-full flex-col">
      <div className="border-b border-border px-6 py-4">
        <div className="flex items-start gap-3">
          <div className="min-w-0 flex-1">
            <p className="text-xs text-muted">Source [{citation.n}]</p>
            <h2 className="mt-0.5 font-serif text-xl font-semibold leading-tight">{title}</h2>
            <p className="mt-1 text-sm">
              {doc ? <>{name}{generic && generic !== name && <span className="text-muted"> ({generic})</span>}</> : <span className="text-muted">Loading label…</span>}
            </p>
          </div>
          {onClose && <button type="button" onClick={onClose} className="text-sm text-muted hover:text-foreground lg:hidden">Close</button>}
        </div>
        <dl className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted">
          <div><dt className="inline">Version </dt><dd className="tabular inline font-mono text-foreground">{String(citation.version)}</dd>
            {doc && doc.versions.length > 1 && <span> of {doc.versions.length}</span>}</div>
          {doc?.effective_time && <div><dt className="inline">Effective </dt><dd className="inline text-foreground">{fmtDate(doc.effective_time)}</dd></div>}
          <div className="min-w-0"><dt className="inline">set_id </dt><dd className="inline break-all font-mono">{citation.set_id}</dd></div>
        </dl>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto px-6 py-5">
        {err && <p className="text-sm text-danger">Could not load the label: {err}. Is the API running on port 8000?</p>}
        {docMatches && section && <Highlighted text={section.text} span={citation.span} />}
        {doc && !docMatches && (
          <div className="space-y-3">
            <p className="text-sm text-muted">The loaded label is not version {String(citation.version) || "(unspecified)"} of this citation&apos;s label. Cited span:</p>
            <p className="prose-label"><mark>{stripChunkHeader(citation.span)}</mark></p>
          </div>
        )}
        {docMatches && !section && (
          <div className="space-y-3">
            <p className="text-sm text-muted">This section is not stored for version {String(citation.version)}. Cited span:</p>
            <p className="prose-label"><mark>{stripChunkHeader(citation.span)}</mark></p>
          </div>
        )}
      </div>
    </div>
  );
}
