import type { AskEvent, AskResponse, DiffResponse, LabelDoc, MetricsResponse } from "./types";
import { mockAsk, mockDiff, mockLabels, mockMetrics } from "./mock";

/** True in the GitHub Pages build: no backend, metrics come from a snapshot of evals/. */
export const STATIC = process.env.NEXT_PUBLIC_STATIC === "1";
export const API_MODE = (process.env.NEXT_PUBLIC_LABELLENS_API ?? "live") === "mock" ? "mock" : "live";
const BASE = (process.env.NEXT_PUBLIC_LABELLENS_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

async function getJSON<T>(path: string): Promise<T> {
  const r = await fetch(BASE + path, { headers: { Accept: "application/json" } });
  if (!r.ok) throw new Error(`${r.status} ${r.statusText} on ${path}`);
  return r.json() as Promise<T>;
}

/** Streams /ask as typed events. Live mode parses SSE from a POST body. */
export async function* ask(question: string, filters?: Record<string, string>): AsyncGenerator<AskEvent> {
  if (API_MODE === "mock") { yield* mockAsk(question); return; }
  const r = await fetch(BASE + "/ask", {
    method: "POST", headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ question, filters, stream: true }),
  });
  if (!r.ok || !r.body) { yield { type: "error", error: `HTTP ${r.status}` }; return; }
  const reader = r.body.getReader(); const dec = new TextDecoder(); let buf = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let idx: number;
    while ((idx = buf.search(/\r?\n\r?\n/)) !== -1) {
      const raw = buf.slice(0, idx); buf = buf.slice(idx).replace(/^\r?\n\r?\n/, "");
      const ev = parseSSE(raw); if (ev) yield ev;
    }
  }
}

export function parseSSE(raw: string): AskEvent | null {
  let event = "message"; const data: string[] = [];
  for (const line of raw.split(/\r?\n/)) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
  }
  if (!data.length) return null;
  let payload: any; try { payload = JSON.parse(data.join("\n")); } catch { payload = data.join("\n"); }
  switch (event) {
    case "token": return { type: "token", text: typeof payload === "string" ? payload : payload.text ?? "" };
    case "answer": return { type: "answer", answer: payload.answer ?? "", abstained: !!payload.abstained };
    case "citations": return { type: "citations", citations: Array.isArray(payload) ? payload : payload.citations ?? [] };
    case "done": return { type: "done", response: (payload.response ?? payload) as AskResponse };
    case "error": return { type: "error", error: payload.error ?? String(payload), detail: payload.detail };
    default: return null;
  }
}

export async function getLabel(setId: string, version?: string | number): Promise<LabelDoc> {
  if (API_MODE === "mock") {
    const l = mockLabels[setId]; if (!l) throw new Error("Label not found"); return l;
  }
  return getJSON(`/label/${encodeURIComponent(setId)}${version != null ? `?version=${version}` : ""}`);
}

export async function getDiff(setId: string, from?: string, to?: string): Promise<DiffResponse> {
  if (API_MODE === "mock") return mockDiff;
  const q = new URLSearchParams(); if (from) q.set("from", from); if (to) q.set("to", to);
  return getJSON(`/diff/${encodeURIComponent(setId)}${q.size ? "?" + q : ""}`);
}

export async function getMetrics(): Promise<MetricsResponse> {
  if (API_MODE === "mock") return mockMetrics;
  return getJSON("/metrics");
}

/** Labels with several stored versions, for the diff view's quick picks. */
export const DIFF_EXAMPLES: { set_id: string; name: string }[] = API_MODE === "mock"
  ? [{ set_id: Object.keys(mockLabels)[0], name: "Coumadin (mock)" }]
  : [
      { set_id: "00c42c5c-d19e-4130-aa08-a8bbd47d3e5b", name: "Enulose (lactulose)" },
      { set_id: "000c044a-12ef-4484-942e-99552b777d58", name: "Calcium acetate" },
      { set_id: "002f9748-b0e8-4b6e-a38b-56930a839491", name: "Eculizumab-aeeb" },
    ];
export const DEMO_SET_ID = DIFF_EXAMPLES[0].set_id;

export async function healthStatus(): Promise<{ up: boolean; warm: boolean }> {
  if (API_MODE === "mock") return { up: true, warm: true };
  try {
    const r = await fetch(BASE + "/health"); const d = await r.json().catch(() => ({}));
    return { up: r.ok, warm: d.warm !== false };
  } catch { return { up: false, warm: false }; }
}

export const health = async (): Promise<boolean> => (await healthStatus()).up;
