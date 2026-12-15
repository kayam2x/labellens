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
                                    "labels": {"supported": true}}]}      # "labels" optional, per label
A sentence with empty evidence (no citation, or a citation that did not resolve) is not scored; the number
skipped is reported. No models are run and nothing is read except the files named on the command line.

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
NEG_MIN_OVERLAP = 0.5        # share of the sentence's content words found in the source before polarity is judged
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


def _negation_mismatch(claim: str, evidence: str) -> bool:
    """Polarity disagreement only: increase/decrease words are replaced by one neutral word on both sides
    before the verifier's agreement check, so a direction flip is not counted as negation."""
    cc, _ = V._canon(claim)
    ec, _ = V._canon(evidence)
    cc, ec = _neutral(cc), _neutral(ec)
    cw = V.content_words(cc)
    if not cw or len(cw & V.content_words(ec)) / len(cw) < NEG_MIN_OVERLAP:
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
    out, skipped = [], 0
    for s in rec.get("sentences", []):
        if not str(s.get("evidence", "")).strip():
            skipped += 1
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
        out.append(row)
    return {"id": rec.get("id"), "sentences": out, "skipped_no_evidence": skipped}


def rows_to_records(rows: list[dict], text_for) -> list[dict]:
    """Build records from stored answer rows (evals/answers_raw*.jsonl shape). `text_for(chunk_id)` returns the
    chunk text. Refused rows are skipped; sentences with no citation are dropped; a citation that points at no
    retrieved chunk gives empty evidence (so it is counted as skipped, not scored)."""
    recs = []
    for r in rows:
        if r.get("not_found"):
            continue
        by_n = {c["n"]: c["chunk_id"] for c in r.get("retrieved", [])}
        sents = []
        for v in r.get("verification", []):
            if not v.get("cited"):
                continue
            ev = "\n".join(text_for(by_n[n]) for n in v["cited"] if n in by_n)
            sents.append({"sentence": v["sentence"], "evidence": ev})
        recs.append({"id": r["id"], "sentences": sents})
    return recs


def report(records: list[dict], threshold: float = SUPPORT_THRESHOLD,
           n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> dict:
    scored = [score_record(r, threshold) for r in records]
    sents = [s for r in scored for s in r["sentences"]]
    out = {"n_questions": len(records),
           "n_questions_with_citations": sum(bool(r["sentences"]) for r in scored),
           "n_sentences": len(sents),
           "n_skipped_no_evidence": sum(r["skipped_no_evidence"] for r in scored),
           "labels": {}, "label_sources": {},
           "settings": {"support_threshold": threshold, "bootstrap_resamples": n_resamples,
                        "bootstrap_seed": seed, "z": Z}}
    for lab in LABELS:
        k = sum(s[lab] for s in sents)
        n = len(sents)
        w = wilson(k, n)
        b = cluster_bootstrap([(sum(s[lab] for s in r["sentences"]), len(r["sentences"])) for r in scored],
                              n_resamples, seed)
        entry = {"k": k, "n": n, "rate": k / n if n else None,
                 "wilson95": list(w) if w else None,
                 "cluster_bootstrap95": list(b) if b else None, "wider95": None}
        if w and b:
            entry["wider95"] = [min(w[0], b[0]), max(w[1], b[1])]
        out["labels"][lab] = entry
        out["label_sources"][lab] = {"auto": sum(s["sources"][lab] == "auto" for s in sents),
                                     "human": sum(s["sources"][lab] == "human" for s in sents)}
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
    text = json.dumps(rep, indent=2, allow_nan=False)
    if a.out:
        Path(a.out).write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
