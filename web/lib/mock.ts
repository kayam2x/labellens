import type { AskEvent, AskResponse, DiffResponse, LabelDoc, MetricsResponse } from "./types";

const WARFARIN = "a1b2c3d4-warfarin";
const interactionText =
  "Drugs that inhibit CYP2C9, CYP1A2, and/or CYP3A4 may increase the INR. Fluconazole is a moderate CYP2C9 inhibitor and has been associated with clinically significant increases in INR. Monitor INR more frequently when starting or stopping fluconazole. Consult the labeling of all concurrently used drugs for further information about interactions with warfarin.";
const boxedText =
  "Warfarin can cause major or fatal bleeding. Perform regular monitoring of INR in all treated patients. Drugs, dietary changes, and other factors affect INR levels achieved with warfarin therapy. Instruct patients about prevention measures to minimize risk of bleeding and to report signs and symptoms of bleeding.";

export const mockLabels: Record<string, LabelDoc> = {
  [WARFARIN]: {
    set_id: WARFARIN, version: 14, effective_time: "2024-08-12", brand: "Coumadin", generic: "warfarin sodium",
    versions: [{ version: 14, effective_time: "2024-08-12" }, { version: 12, effective_time: "2022-11-03" }],
    sections: [
      { loinc_code: "34066-1", title: "Boxed Warning", text: boxedText },
      { loinc_code: "34073-7", title: "Drug Interactions", text: interactionText },
      { loinc_code: "34068-7", title: "Dosage and Administration", text: "Individualize dosing regimen for each patient, and adjust based on INR response. The initial dose is 2 to 5 mg once daily." },
    ],
  },
};

const answerText =
  "Yes. The warfarin label states that fluconazole, a moderate CYP2C9 inhibitor, has been associated with clinically significant increases in INR [1]. It advises monitoring INR more frequently when starting or stopping fluconazole [1]. The boxed warning notes that warfarin can cause major or fatal bleeding [2].";

const answered: AskResponse = {
  answer: answerText, abstained: false, latency_ms: 1840, tokens: { prompt: 1422, completion: 71 },
  abstain_reason: null, model: "mock", dropped_sentences: [],
  citations: [
    { n: 1, set_id: WARFARIN, version: 14, section: "Drug Interactions", span: "Fluconazole is a moderate CYP2C9 inhibitor and has been associated with clinically significant increases in INR." },
    { n: 2, set_id: WARFARIN, version: 14, section: "Boxed Warning", span: "Warfarin can cause major or fatal bleeding." },
  ],
  retrieved: [
    { n: 1, set_id: WARFARIN, version: 14, section: "Drug Interactions", score: 0.91, text: interactionText },
    { n: 2, set_id: WARFARIN, version: 14, section: "Boxed Warning", score: 0.74, text: boxedText },
  ],
  disclaimer: "Not medical advice. Research and education only.",
};

const abstained: AskResponse = {
  answer: "", abstained: true, latency_ms: 610, tokens: { prompt: 980, completion: 4 }, citations: [],
  abstain_reason: "low_retrieval_score", model: "mock", retrieved: [
    { n: 1, set_id: WARFARIN, version: 14, section: "Dosage and Administration", score: 0.12, text: "Individualize dosing regimen for each patient..." },
  ],
  disclaimer: "Not medical advice. Research and education only.",
};

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** Questions mentioning warfarin/fluconazole get an answer; anything else abstains (G5 demo). */
export async function* mockAsk(question: string): AsyncGenerator<AskEvent> {
  const hit = /warfarin|fluconazole|coumadin|inr/i.test(question);
  const res = hit ? answered : abstained;
  await sleep(350);
  if (hit) {
    for (const word of res.answer.split(/(?<= )/)) { await sleep(28); yield { type: "token", text: word }; }
  } else {
    yield { type: "token", text: "NOT_FOUND" };
  }
  yield { type: "answer", answer: res.answer, abstained: res.abstained };
  yield { type: "citations", citations: res.citations };
  yield { type: "done", response: res };
}

export const mockDiff: DiffResponse = {
  set_id: WARFARIN, from: 12, to: 14, versions: mockLabels[WARFARIN].versions,
  sections: [
    { loinc_code: "34066-1", title: "Boxed Warning", status: "changed", ops: [
      { op: "equal", from: "Warfarin can cause major or fatal bleeding.", to: "Warfarin can cause major or fatal bleeding." },
      { op: "replace", from: " Bleeding is more likely to occur during the starting period and with a higher dose.", to: "" },
      { op: "equal", from: " Perform regular monitoring of INR in all treated patients.", to: " Perform regular monitoring of INR in all treated patients." },
      { op: "insert", from: "", to: " Instruct patients about prevention measures to minimize risk of bleeding and to report signs and symptoms of bleeding." },
    ] },
    { loinc_code: "34073-7", title: "Drug Interactions", status: "changed", ops: [
      { op: "equal", from: "Drugs that inhibit CYP2C9, CYP1A2, and/or CYP3A4 may increase the INR.", to: "Drugs that inhibit CYP2C9, CYP1A2, and/or CYP3A4 may increase the INR." },
      { op: "replace", from: " Fluconazole may increase INR.", to: " Fluconazole is a moderate CYP2C9 inhibitor and has been associated with clinically significant increases in INR." },
    ] },
  ],
};

export const mockMetrics: MetricsResponse = {
  runtime: { queries: 128, abstain_rate: 0.17, latency_ms_p50: 1720, latency_ms_p95: 3940 },
  evals: { rows: [
    { system: "BM25 only", recall_at_8: 0.61, mrr: 0.48, faithfulness: 0.81, citation_precision: 0.72, abstention_accuracy: 0.66, p50_ms: 1210, p95_ms: 2600 },
    { system: "Dense only", recall_at_8: 0.66, mrr: 0.52, faithfulness: 0.83, citation_precision: 0.75, abstention_accuracy: 0.69, p50_ms: 1290, p95_ms: 2810 },
    { system: "Hybrid (RRF)", recall_at_8: 0.74, mrr: 0.60, faithfulness: 0.86, citation_precision: 0.80, abstention_accuracy: 0.74, p50_ms: 1360, p95_ms: 3050 },
    { system: "Hybrid + rerank", recall_at_8: 0.82, mrr: 0.71, faithfulness: 0.91, citation_precision: 0.87, abstention_accuracy: 0.83, p50_ms: 1720, p95_ms: 3940 },
  ] },
  evals_markdown: null,
};
