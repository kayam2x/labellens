"""Citation-quality metric for eval set v2. Spec: docs/spec-eval-set-v2.md ("Citation-quality metric").

For every cited sentence in an answer, three yes/no labels against the cited chunk text:
  supported          the cited text supports the sentence
  negation_mismatch  the sentence and the cited text disagree on polarity (direction words are ignored here;
                     only judged when at least half of the sentence's content words appear in the source)
  unit_mismatch      the sentence gives a quantity that differs from a quantity in the cited text in
                     value or unit (40 mg vs 40 mcg, 40 mg vs 80 mg); a quantity the source never
                     mentions is unsupported, not a unit mismatch

Each label is either assigned by hand (a "labels" dict on the sentence) or computed here from the same rule
layer the verifier uses (labellens.answer.verify). Automatic labels share the verifier's blind spots, so the
report counts how many labels were human and how many automatic.

Each label is reported as k / n over cited sentences with a 95% Wilson interval, and with a per-question
cluster bootstrap interval (sentences of one answer are not independent, so Wilson alone is too narrow);
`wider95` is the union of the two and is the one to quote.

Input records (JSONL, one per answered question):
  {"id": "v2-0001", "sentences": [{"sentence": "...", "evidence": "<text of the cited chunks>",
                                    "cited": [1, 2], "dangling": [9], "dropped_sources": [2],
                                    "labels": {"supported": true}}]}      # all but sentence/evidence optional
Every claim sentence of an answer lands in exactly one bucket and every bucket is reported, none is dropped:
  scored            has evidence text: gets the three labels (the cited-only view, `labels`)
  uncited           the model gave no citation
  dangling-only     it cited only sources that were not retrieved (verify.py stores these as cited=[], so only
                    the raw answer shows them)
  skipped_no_evidence  it cites a retrieved source whose text is blank or missing: a data error. Counted as
                    unsupported in `all_claims`, and `--split test` refuses to produce numbers while any exist
Also reported: dangling references (also inside scored sentences), sources the verifier narrowed away from a
supported sentence, honest-gap statements the verifier does not treat as claims, and sentences whose negation
label was not judged because of the overlap gate. `all_claims.supported` counts uncited, dangling-only and
skipped sentences as unsupported; quote it next to the cited-only rate. Mismatch labels have no all-claims view:
text that is not there cannot disagree with its source, and a bigger denominator would only flatter the rate.
No models are run and nothing is read except the files named on the command line.

    python -m evals.citation_quality records.jsonl --eval-set evals/eval_set_v2.jsonl --split test --out result.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

import importlib
V = importlib.import_module("labellens.answer.verify")   # the package re-exports a function named verify

LABELS = ("supported", "negation_mismatch", "unit_mismatch")
Z = 1.96
SUPPORT_THRESHOLD = 0.6      # the deployed verifier threshold; lexical_score >= this (and > 0) counts as supported
NEG_MIN_OVERLAP = 0.5        # FROZEN (docs/spec-eval-set-v2.md): share of the sentence's content words found in the source before polarity is judged
BOOTSTRAP_SEED = 20261214    # same seed convention as evals/retune.py
BOOTSTRAP_RESAMPLES = 10_000

_UP_I = re.compile(V._UP.pattern, re.I)
_DOWN_I = re.compile(V._DOWN.pattern, re.I)


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float] | None:
    """Wilson score interval for k successes in n trials; None when n == 0."""
    if k < 0 or k > n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def cluster_bootstrap(clusters: list[tuple[int, int]], n_resamples: int = BOOTSTRAP_RESAMPLES,
                      seed: int = BOOTSTRAP_SEED) -> tuple[float, float] | None:
    """95% percentile interval for sum(k)/sum(n), resampling whole questions with replacement.
    `clusters` is one (k, n) per question. Questions with n == 0 carry no sentences and are dropped."""
    cl = [(k, n) for k, n in clusters if n > 0]
    if not cl:
        return None
    ks = np.array([k for k, _ in cl], dtype=float)
    ns = np.array([n for _, n in cl], dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(cl), size=(n_resamples, len(cl)))
    rates = ks[idx].sum(axis=1) / ns[idx].sum(axis=1)
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return float(lo), float(hi)


def _neutral(text: str) -> str:
    return _DOWN_I.sub("change", _UP_I.sub("change", text))


def _polarity_inputs(claim: str, evidence: str):
    cc, _ = V._canon(claim)
    ec, _ = V._canon(evidence)
    cc, ec = _neutral(cc), _neutral(ec)
    cw = V.content_words(cc)
    judged = bool(cw) and len(cw & V.content_words(ec)) / len(cw) >= NEG_MIN_OVERLAP
    return cc, cw, ec, judged


def polarity_judged(claim: str, evidence: str) -> bool:
    """False when the sentence shares too little with its source for a polarity comparison to mean anything
    (the NEG_MIN_OVERLAP gate). Such a sentence can never be labelled a negation mismatch."""
    return _polarity_inputs(claim, evidence)[3]


def _negation_mismatch(claim: str, evidence: str) -> bool:
    """Polarity disagreement only: increase/decrease words are replaced by one neutral word on both sides
    before the verifier's agreement check, so a direction flip is not counted as negation."""
    cc, cw, ec, judged = _polarity_inputs(claim, evidence)
    if not judged:
        return False   # barely about the same thing (a shared drug name only): nothing to contradict
    return not V._agrees(cc, cw, ec)


def _qty_parts(tok: str) -> tuple[str, str, str]:
    dim, den, val = tok[len("qty"):].split("x", 2)
    return dim, den, val


def _unit_mismatch(claim: str, evidence: str) -> bool:
    """A claim quantity (number plus a known unit) that the source lacks, while the source has a quantity of
    the same dimension and denominator with another value, or the same number with another unit."""
    _, cq = V._canon(claim)
    _, eq = V._canon(evidence)
    have = {q.tok for q in eq}
    for q in cq:
        if q.tok in have:
            continue
        qd, qden, _ = _qty_parts(q.tok)
        for e in eq:
            ed, eden, _ = _qty_parts(e.tok)
            if (ed, eden) == (qd, qden) or e.raw == q.raw:
                return True
    return False


def label_sentence(sentence: str, evidence: str, threshold: float = SUPPORT_THRESHOLD) -> dict:
    score = V.lexical_score(sentence, evidence)
    return {"supported": score > 0 and score >= threshold,
            "negation_mismatch": _negation_mismatch(sentence, evidence),
            "unit_mismatch": _unit_mismatch(sentence, evidence)}


def score_record(rec: dict, threshold: float = SUPPORT_THRESHOLD) -> dict:
    out = {"id": rec.get("id"), "sentences": [], "n_uncited": 0, "n_dangling_only": 0, "skipped_no_evidence": 0,
           "n_dangling_refs": 0, "n_sentences_with_dangling": 0, "n_sources_narrowed": 0, "n_sentences_narrowed": 0,
           "n_polarity_not_judged": 0, "n_gap_statements": int(rec.get("n_gap_statements", 0)),
           "raw_answer_parsed": rec.get("raw_answer_parsed", True)}
    for s in rec.get("sentences", []):
        dangling, dropped = s.get("dangling") or [], s.get("dropped_sources") or []
        out["n_dangling_refs"] += len(dangling)
        out["n_sentences_with_dangling"] += bool(dangling)
        out["n_sources_narrowed"] += len(dropped)
        out["n_sentences_narrowed"] += bool(dropped)
        if not str(s.get("evidence", "")).strip():
            if s.get("cited"):
                out["skipped_no_evidence"] += 1      # cites a retrieved source, but its text is blank or missing
            elif dangling:
                out["n_dangling_only"] += 1
            else:
                out["n_uncited"] += 1
            continue
        human = s.get("labels") or {}
        for k, v in human.items():
            if k not in LABELS:
                raise ValueError(f"{rec.get('id')}: unknown label {k!r}")
            if not isinstance(v, bool):
                raise ValueError(f"{rec.get('id')}: label {k!r} must be true or false, got {v!r}")
        auto = label_sentence(s["sentence"], s["evidence"], threshold)
        row = {k: human.get(k, auto[k]) for k in LABELS}
        row["sources"] = {k: "human" if k in human else "auto" for k in LABELS}
        out["sentences"].append(row)
        if "negation_mismatch" not in human and not polarity_judged(s["sentence"], s["evidence"]):
            out["n_polarity_not_judged"] += 1
    return out


def rows_to_records(rows: list[dict], text_for) -> list[dict]:
    """Build records from stored answer rows (evals/answers_raw*.jsonl shape). `text_for(chunk_id)` returns the
    chunk text. Refused rows (not_found) are not answers and are skipped.

    The raw answer is re-parsed with verify.parse_answer, because the stored `verification[].cited` has already
    lost dangling citations (cited numbers outside the retrieved list) and, for supported sentences, the sources
    that did not pass. Every claim sentence is kept; evidence is the text of all of its valid citations as the
    model wrote them, not the narrowed set. Honest-gap statements ("X: not mentioned in the sources.") are not
    claims, as in verify(); they are only counted. A row without raw_answer falls back to the stored
    verification list and is marked raw_answer_parsed=False (dangling citations cannot be seen there)."""
    recs = []
    for r in rows:
        if r.get("not_found"):
            continue
        by_n = {c["n"]: c["chunk_id"] for c in r.get("retrieved", [])}

        def evidence(ns):
            return "\n".join(text_for(by_n[n]) for n in ns if n in by_n)

        sents, gaps = [], 0
        if "raw_answer" in r:
            checks = {}
            for v in r.get("verification", []):
                checks.setdefault(v["sentence"], v)
            for p in V.parse_answer(r["raw_answer"]):
                if not V.content_words(p.text):
                    continue
                cited = list(dict.fromkeys(p.cited))
                valid = [n for n in cited if n in by_n]
                if (not valid or p.inherited) and V._GAP.search(p.text) and len(V.content_words(p.text)) <= 8:
                    gaps += 1
                    continue
                chk = checks.get(p.text)
                dropped = [n for n in valid if n not in chk["cited"]] if chk and chk.get("supported") else []
                sents.append({"sentence": p.text, "evidence": evidence(valid), "cited": valid,
                              "dangling": [n for n in cited if n not in by_n], "dropped_sources": dropped})
        else:
            for v in r.get("verification", []):
                valid = [n for n in v.get("cited", []) if n in by_n]
                sents.append({"sentence": v["sentence"], "evidence": evidence(valid), "cited": valid,
                              "dangling": [], "dropped_sources": []})
        recs.append({"id": r["id"], "sentences": sents, "n_gap_statements": gaps,
                     "raw_answer_parsed": "raw_answer" in r})
    return recs


def _label_entry(k: int, n: int, clusters, n_resamples: int, seed: int) -> dict:
    w = wilson(k, n)
    b = cluster_bootstrap(clusters, n_resamples, seed)
    entry = {"k": k, "n": n, "rate": k / n if n else None,
             "wilson95": list(w) if w else None,
             "cluster_bootstrap95": list(b) if b else None, "wider95": None}
    if w and b:
        entry["wider95"] = [min(w[0], b[0]), max(w[1], b[1])]
    return entry


def report(records: list[dict], threshold: float = SUPPORT_THRESHOLD,
           n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> dict:
    scored = [score_record(r, threshold) for r in records]
    sents = [s for r in scored for s in r["sentences"]]

    def total(key):
        return sum(r[key] for r in scored)

    unsupported_extra = [r["n_uncited"] + r["n_dangling_only"] + r["skipped_no_evidence"] for r in scored]
    out = {"n_questions": len(records),
           "n_questions_with_citations": sum(bool(r["sentences"]) for r in scored),
           "n_sentences": len(sents),
           "n_claim_sentences": len(sents) + sum(unsupported_extra),
           "n_uncited_sentences": total("n_uncited"),
           "n_dangling_only_sentences": total("n_dangling_only"),
           "n_dangling_citations": total("n_dangling_refs"),
           "n_sentences_with_dangling": total("n_sentences_with_dangling"),
           "n_sources_narrowed": total("n_sources_narrowed"),
           "n_sentences_narrowed": total("n_sentences_narrowed"),
           "n_skipped_no_evidence": total("skipped_no_evidence"),
           "n_gap_statements": total("n_gap_statements"),
           "n_polarity_not_judged": total("n_polarity_not_judged"),
           "n_records_without_raw_answer": sum(not r["raw_answer_parsed"] for r in scored),
           "labels": {}, "label_sources": {},
           "settings": {"support_threshold": threshold, "negation_min_overlap": NEG_MIN_OVERLAP,
                        "bootstrap_resamples": n_resamples, "bootstrap_seed": seed, "z": Z}}
    for lab in LABELS:
        entry = _label_entry(sum(s[lab] for s in sents), len(sents),
                             [(sum(s[lab] for s in r["sentences"]), len(r["sentences"])) for r in scored],
                             n_resamples, seed)
        if lab == "negation_mismatch":
            entry["n_polarity_not_judged"] = out["n_polarity_not_judged"]
        out["labels"][lab] = entry
        out["label_sources"][lab] = {"auto": sum(s["sources"][lab] == "auto" for s in sents),
                                     "human": sum(s["sources"][lab] == "human" for s in sents)}
    all_n = out["n_claim_sentences"]
    out["all_claims"] = {"n_claims": all_n, "supported": _label_entry(
        sum(s["supported"] for s in sents), all_n,
        [(sum(s["supported"] for s in r["sentences"]), len(r["sentences"]) + x) for r, x in zip(scored, unsupported_extra)],
        n_resamples, seed)}
    return out


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("records", help="JSONL of records (see module docstring)")
    ap.add_argument("--eval-set", help="eval_set_v2.jsonl; with --split, keep only that split's questions")
    ap.add_argument("--split", choices=("tune", "test"), help="report this split only (the spec reports test)")
    ap.add_argument("--out", help="write the result JSON here (default: print)")
    ap.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    ap.add_argument("--threshold", type=float, default=SUPPORT_THRESHOLD)
    ap.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    a = ap.parse_args(argv)
    recs = _read_jsonl(a.records)
    if a.split:
        if not a.eval_set:
            print("--split needs --eval-set", file=sys.stderr)
            return 1
        split_of = {r["id"]: r["split"] for r in _read_jsonl(a.eval_set)}
        unknown = sorted(r["id"] for r in recs if r["id"] not in split_of)
        if unknown:
            print(f"ERROR records not in the eval set: {unknown[:5]}", file=sys.stderr)
            return 1
        recs = [r for r in recs if split_of[r["id"]] == a.split]
    rep = report(recs, a.threshold, a.resamples, a.seed)
    rep["split"] = a.split
    if a.split == "test" and rep["n_skipped_no_evidence"] > 0:
        print(f"ERROR n_skipped_no_evidence = {rep['n_skipped_no_evidence']}: sentences cite a retrieved source whose "
              "text is blank or missing. Fix the chunk lookup; no test numbers are written from partial evidence.",
              file=sys.stderr)
        return 1
    text = json.dumps(rep, indent=2, allow_nan=False)
    if a.out:
        Path(a.out).write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
