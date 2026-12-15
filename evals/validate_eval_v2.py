"""Validator for the v2 hand-written eval set. Spec: docs/spec-eval-set-v2.md.

    python -m evals.validate_eval_v2 evals/eval_set_v2.jsonl                  # per-row checks (partial drafts OK)
    python -m evals.validate_eval_v2 evals/eval_set_v2.jsonl --strict-counts  # release gate: counts, split, no TODOs

Reads files only. No models, no network, never writes. Exit 0 = no errors, 1 = errors, 2 = a frozen
reference file no longer matches its recorded hash (stop and tell the owner).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from . import tune as T

ROOT = Path(__file__).resolve().parent
DEFAULT_SET = ROOT / "eval_set_v2.jsonl"
G5_NEW = ROOT / "golden_g5_new.jsonl"

# Pinned references. A change to either source file means the "never seen" guarantee is gone.
# The G5 hash is the one frozen in feat/arch:docs/handoff/tune-plan.md ("New G5 ids").
FROZEN_G5_IDS_SHA256 = "a209ef6811b38e5ce53b8dd121205f43f50286e9cda1f4ae6212bfe5899ead82"
# Test half of evals/answers_raw.jsonl under evals.tune.split (sha1-of-id, stratified by category).
HELDOUT_IDS_SHA256 = "f1663e0bd07471927d258cf36f77d3badc5f1edee516ef018d5f0f88cafe72e7"

REQUIRED_FIELDS = ("id", "question", "answerable", "drug", "gold_source", "gold_span", "split", "author", "date")
OPTIONAL_FIELDS = ("expected_challenge",)
CHALLENGES = ("negation", "unit", "wrong-drug", "unanswerable", "direction")
SPLITS = ("tune", "test")

MIN_TOTAL = 150
MIN_ANSWERABLE = 60
TEST_SHARE = (0.55, 0.65)          # declared ratio is 40 tune / 60 test
MIN_TUNE_ANSWERABLE = 24           # 40% of 60
MIN_TEST_ANSWERABLE = 36           # 60% of 60
NEAR_DUP_JACCARD = 0.85

ID_RE = re.compile(r"^v2-\d{4}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SOURCE_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}:\d{4,6}-\d$")
MACHINE_AUTHOR_TOKENS = {"generated", "template", "templated", "claude", "gpt", "llm", "auto", "ai", "bot", "model"}


class ReferenceError(RuntimeError):
    """A frozen reference file no longer matches its recorded hash."""


@dataclass
class Issue:
    code: str
    message: str
    line: int | None = None
    row_id: str | None = None

    def __str__(self) -> str:
        where = f"line {self.line}" if self.line else "file"
        who = f" [{self.row_id}]" if self.row_id else ""
        return f"{where}{who} {self.code}: {self.message}"


@dataclass
class Report:
    errors: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


@dataclass
class References:
    heldout: dict[str, str]     # id -> question, the existing 50-question held-out split
    g5_frozen: dict[str, str]   # id -> question, the 60 frozen new-G5 test questions


def _digest(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def load_references(raw_path: Path | None = None, g5_path: Path | None = None) -> References:
    raw_path = Path(raw_path or T.RAW)
    g5_path = Path(g5_path or G5_NEW)
    rows = T.read_rows(raw_path)
    _, test = T.split(rows)
    heldout = {r["id"]: r["question"] for r in test}
    if _digest(heldout) != HELDOUT_IDS_SHA256:
        raise ReferenceError(f"held-out ids from {raw_path} do not match the pinned hash "
                             f"({len(heldout)} ids); the existing test split changed")
    g5 = {}
    for line in g5_path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            g5[d["id"]] = d["question"]
    if _digest(g5) != FROZEN_G5_IDS_SHA256:
        raise ReferenceError(f"new-G5 ids from {g5_path} do not match the frozen hash "
                             f"({len(g5)} ids); the 60 frozen test ids changed")
    return References(heldout=heldout, g5_frozen=g5)


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t).split())


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def _is_placeholder(row: dict) -> bool:
    q = row.get("question")
    return isinstance(q, str) and q.strip().upper().startswith("TODO")


def _nonempty_str(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _check_schema(row: dict, add) -> None:
    for f in REQUIRED_FIELDS:
        if f not in row:
            add("missing-field", f"required field '{f}' is missing")
    for f in row:
        if f not in REQUIRED_FIELDS and f not in OPTIONAL_FIELDS:
            add("unknown-field", f"unknown field '{f}'")
    if "id" in row and not (isinstance(row["id"], str) and ID_RE.match(row["id"])):
        add("bad-id", f"id must look like v2-0001, got {row['id']!r}")
    if "question" in row and not _nonempty_str(row["question"]):
        add("bad-question", "question must be a non-empty string")
    if "answerable" in row and not isinstance(row["answerable"], bool):
        add("bad-answerable", "answerable must be true or false")
    if "drug" in row and not _nonempty_str(row["drug"]):
        add("bad-drug", "drug must be a non-empty string")
    if "split" in row and row["split"] not in SPLITS:
        add("bad-split", f"split must be one of {SPLITS}, got {row['split']!r}")
    if "author" in row:
        if not _nonempty_str(row["author"]):
            add("bad-author", "author must be a non-empty string")
        elif set(re.findall(r"[a-z0-9]+", row["author"].lower())) & MACHINE_AUTHOR_TOKENS:
            add("author-not-owner", f"author {row['author']!r} looks machine-made; questions must be hand-written")
    if "date" in row:
        d = row["date"]
        ok = isinstance(d, str) and DATE_RE.match(d) is not None
        if ok:
            try:
                dt.date.fromisoformat(d)
            except ValueError:
                ok = False
        if not ok:
            add("bad-date", f"date must be a real YYYY-MM-DD date, got {d!r}")
    if "expected_challenge" in row and row["expected_challenge"] not in CHALLENGES:
        add("bad-challenge", f"expected_challenge must be one of {CHALLENGES}, got {row['expected_challenge']!r}")
    ans = row.get("answerable")
    if ans is True:
        if "gold_source" in row and not _nonempty_str(row["gold_source"]):
            add("gold-required", "answerable rows need gold_source")
        elif "gold_source" in row and not SOURCE_RE.match(row["gold_source"]):
            add("bad-gold-source", "gold_source must be '<set_id uuid>:<LOINC section>', "
                                   f"e.g. 017bc6a3-5b3d-2381-e063-6394a90abece:34070-3; got {row['gold_source']!r}")
        if "gold_span" in row and not _nonempty_str(row["gold_span"]):
            add("gold-required", "answerable rows need gold_span (verbatim label text)")
    elif ans is False:
        for f in ("gold_source", "gold_span"):
            if row.get(f) not in (None, ""):
                add("gold-forbidden", f"unanswerable rows must have {f} null")
    if row.get("expected_challenge") == "unanswerable" and ans is True:
        add("challenge-mismatch", "expected_challenge 'unanswerable' on a row with answerable=true")


def validate_rows(rows: list[dict], refs: References, strict_counts: bool = False,
                  lines: list[int] | None = None) -> Report:
    rep = Report()
    lines = lines or list(range(1, len(rows) + 1))
    seen_ids: dict[str, int] = {}
    seen_q: dict[str, str] = {}
    ho_norm = {i: normalize(q) for i, q in refs.heldout.items()}
    g5_norm = {i: normalize(q) for i, q in refs.g5_frozen.items()}
    ho_by_text = {t: i for i, t in ho_norm.items()}
    g5_by_text = {t: i for i, t in g5_norm.items()}
    placeholders = 0

    for row, ln in zip(rows, lines):
        rid = row.get("id") if isinstance(row.get("id"), str) else None

        def add(code, msg, sev="error", _ln=ln, _rid=rid):
            (rep.errors if sev == "error" else rep.warnings).append(Issue(code, msg, _ln, _rid))

        if rid is not None:
            if rid in seen_ids:
                add("duplicate-id", f"id {rid} already used on line {seen_ids[rid]}")
            else:
                seen_ids[rid] = ln
            if rid in refs.heldout:
                add("leak-heldout-id", f"id {rid} is in the existing 50-question held-out split")
            if rid in refs.g5_frozen:
                add("leak-g5-id", f"id {rid} is one of the 60 frozen G5 test ids")

        if _is_placeholder(row):
            placeholders += 1
            for f in REQUIRED_FIELDS:
                if f not in row:
                    add("missing-field", f"required field '{f}' is missing")
            if "id" in row and not (isinstance(row["id"], str) and ID_RE.match(row["id"])):
                add("bad-id", f"id must look like v2-0001, got {row['id']!r}")
            add("placeholder", "TODO placeholder row (fill in before release)", sev="warning")
            continue

        _check_schema(row, add)

        q = row.get("question")
        if _nonempty_str(q):
            n = normalize(q)
            if n in seen_q:
                add("duplicate-question", f"same question as {seen_q[n]} after normalizing")
            else:
                seen_q[n] = rid or f"line {ln}"
            if n in ho_by_text:
                add("leak-heldout-text", f"question matches held-out question {ho_by_text[n]}")
            else:
                near = max(((_jaccard(n, t), i) for i, t in ho_norm.items()), default=(0.0, ""))
                if near[0] >= NEAR_DUP_JACCARD:
                    add("near-duplicate-heldout", f"token overlap {near[0]:.2f} with held-out {near[1]}", sev="warning")
            if n in g5_by_text:
                add("leak-g5-text", f"question matches frozen G5 question {g5_by_text[n]}")
            else:
                near = max(((_jaccard(n, t), i) for i, t in g5_norm.items()), default=(0.0, ""))
                if near[0] >= NEAR_DUP_JACCARD:
                    add("near-duplicate-g5", f"token overlap {near[0]:.2f} with frozen G5 {near[1]}", sev="warning")

    real = [r for r in rows if not _is_placeholder(r)]
    stats = {"rows": len(rows), "placeholders": placeholders, "total": len(real),
             "answerable": sum(r.get("answerable") is True for r in real),
             "unanswerable": sum(r.get("answerable") is False for r in real)}
    for s in SPLITS:
        sub = [r for r in real if r.get("split") == s]
        stats[s] = len(sub)
        stats[f"{s}_answerable"] = sum(r.get("answerable") is True for r in sub)
        stats[f"{s}_ids_sha256"] = _digest([r["id"] for r in sub if isinstance(r.get("id"), str)])
    rep.stats = stats

    if strict_counts:
        def fail(code, msg):
            rep.errors.append(Issue(code, msg))
        if placeholders:
            fail("placeholder-in-release", f"{placeholders} TODO placeholder rows remain")
        if stats["total"] < MIN_TOTAL:
            fail("count-total", f"{stats['total']} questions, need at least {MIN_TOTAL}")
        if stats["answerable"] < MIN_ANSWERABLE:
            fail("count-answerable", f"{stats['answerable']} answerable questions, need at least {MIN_ANSWERABLE}")
        if stats["total"]:
            share = stats["test"] / stats["total"]
            if not TEST_SHARE[0] <= share <= TEST_SHARE[1]:
                fail("split-ratio", f"test share is {share:.2f}, declared 0.60 (allowed {TEST_SHARE[0]} to {TEST_SHARE[1]})")
        if stats["tune_answerable"] < MIN_TUNE_ANSWERABLE:
            fail("split-answerable", f"tune has {stats['tune_answerable']} answerable questions, need at least {MIN_TUNE_ANSWERABLE}")
        if stats["test_answerable"] < MIN_TEST_ANSWERABLE:
            fail("split-answerable", f"test has {stats['test_answerable']} answerable questions, need at least {MIN_TEST_ANSWERABLE}")
    return rep


def validate_file(path: Path, refs: References, strict_counts: bool = False) -> Report:
    path = Path(path)
    if not path.exists():
        rep = Report()
        rep.errors.append(Issue("no-file", f"{path} does not exist"))
        return rep
    rows, lines, bad = [], [], []
    for ln, text in enumerate(path.read_text().splitlines(), 1):
        if not text.strip():
            continue
        try:
            d = json.loads(text)
        except json.JSONDecodeError as e:
            bad.append(Issue("bad-json", str(e), ln))
            continue
        if not isinstance(d, dict):
            bad.append(Issue("not-object", "each line must be a JSON object", ln))
            continue
        rows.append(d)
        lines.append(ln)
    rep = validate_rows(rows, refs, strict_counts=strict_counts, lines=lines)
    rep.errors = bad + rep.errors
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", nargs="?", default=str(DEFAULT_SET))
    ap.add_argument("--strict-counts", action="store_true",
                    help="release gate: >=150 total, >=60 answerable, split ratio, no placeholders")
    a = ap.parse_args(argv)
    try:
        refs = load_references()
    except ReferenceError as e:
        print(f"REFERENCE CHANGED: {e}", file=sys.stderr)
        return 2
    rep = validate_file(Path(a.path), refs, strict_counts=a.strict_counts)
    for i in rep.errors:
        print(f"ERROR   {i}")
    for i in rep.warnings:
        print(f"warning {i}")
    s = rep.stats
    if s:
        print(f"rows {s['rows']} (placeholders {s['placeholders']}); real {s['total']}: "
              f"answerable {s['answerable']}, unanswerable {s['unanswerable']}; "
              f"tune {s['tune']} ({s['tune_answerable']} answerable), test {s['test']} ({s['test_answerable']} answerable)")
        print(f"tune ids sha256 {s['tune_ids_sha256']}\ntest ids sha256 {s['test_ids_sha256']}")
    print(f"{len(rep.errors)} errors, {len(rep.warnings)} warnings"
          + (" (strict counts)" if a.strict_counts else " (per-row checks only)"))
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
