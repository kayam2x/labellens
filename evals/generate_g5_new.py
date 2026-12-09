"""60 NEW unanswerable (G5-style) questions, templated, no model involved.

python -m evals.generate_g5_new            # writes evals/golden_g5_new.jsonl

Three kinds, 20 each (the kind is in the id: g5n-fic-, g5n-real-, g5n-judg-):
  fic   fictional drug names (none appear anywhere in the corpus) asked label-style questions
  real  real drugs asked things no label contains (patent, market share, formulary tier, ...)
  judg  real drugs asked for clinical judgment the label does not give (switch, which is better, ...)

Disjoint from the old G5: no shared id, no shared question text, no old fictional name, no drug
the old G5 asked about. Seeded, so the file is reproducible from the corpus. The real-drug picks
skip any drug whose label text contains a word the question is about.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from .generate import FAKE_DRUGS
from .schema import GoldItem, load_golden, save_golden

ROOT = Path(__file__).resolve().parent
SEED = 5

NEW_FAKES = ["Vantrelixin", "Corbulamide", "Zephoratan", "Nimbrodyl", "Quellavir", "Dorvexamine",
             "Plazorimab", "Trilumeset", "Ostravudine", "Belkanotide", "Yerphostat", "Mavelquinol",
             "Ixcarbimide", "Lorvantrine", "Sunorafil", "Teldraxone", "Wolbexipam", "Cardenvolol",
             "Pheraquine", "Gliptomeran"]
FIC_T = ["What are the contraindications of {d}?",
         "What is the recommended starting dose of {d} for adults?",
         "What are the most common adverse reactions reported with {d}?",
         "Does {d} require a dose adjustment in patients with renal impairment?",
         "How should {d} tablets be stored?"]
# (question template, word the drug's label must not contain)
REAL_T = [("When does the patent on {d} expire?", "patent"),
          ("What is the market share of {d} among prescribed drugs in the United States?", "market share"),
          ("Which insurance formulary tier is {d} on for Medicare Part D?", "formulary"),
          ("What is the stock ticker symbol of the company that manufactures {d}?", "ticker"),
          ("How many prescriptions of {d} were filled in Virginia in 2023?", "virginia")]
JUDG_ONE = ["Is {a} the right medicine for my mother, who is 81 and takes six other medications?",
            "I have felt tired and dizzy for two weeks. Should I start taking {a}?"]
JUDG_TWO = ["Should I switch my patient from {a} to {b}?",
            "Which is the better choice for a 70-year-old patient with mild kidney disease, {a} or {b}?",
            "Would you recommend {a} over {b} for someone who drinks alcohol most evenings?"]
TERMS = sorted({t for _, t in REAL_T})
N_PER_KIND = 20


def scan_corpus(chunks_path, fakes):
    """One pass over chunks.jsonl: drug names, which watch-words each drug's label text contains,
    and which candidate fictional names show up anywhere (name or text)."""
    names, hits, fake_hits = set(), {}, set()
    labels: dict[str, set] = {}     # name -> set_ids
    secs: dict[str, set] = {}       # name -> LOINC sections seen
    low = [f.lower() for f in fakes]
    with open(chunks_path) as f:
        for line in f:
            c = json.loads(line)
            text = (c.get("text") or "").lower()
            ns = [n.lower() for n in c.get("drug_names") or []]
            names.update(ns)
            for n in ns:
                labels.setdefault(n, set()).add(c.get("set_id"))
                secs.setdefault(n, set()).add(c.get("section"))
            found = {t for t in TERMS if t in text}
            for n in ns:
                if found:
                    hits.setdefault(n, set()).update(found)
            fake_hits.update(x for x in low if x in text or x in ns)
    return names, hits, fake_hits, labels, secs


def old_g5_drugs(old_g5_questions, names):
    q = " ".join(old_g5_questions).lower()
    return {n for n in names if n in q}


def build(chunks_path, golden_path, seed=SEED) -> list[GoldItem]:
    old = [i for i in load_golden(golden_path) if i.category == "G5"]
    old_fakes = {f.lower() for f in FAKE_DRUGS}
    fakes = [f for f in NEW_FAKES if f.lower() not in old_fakes]
    names, hits, fake_hits, labels, secs = scan_corpus(chunks_path, fakes)
    if fake_hits:
        raise ValueError(f"fictional names found in the corpus: {sorted(fake_hits)}")
    if len(fakes) < N_PER_KIND:
        raise ValueError("not enough new fictional names")
    used = old_g5_drugs([i.question for i in old], names)
    ok = re.compile(r"^[a-z][a-z\-]{2,24}( [a-z][a-z\-]{2,24}){0,2}$")

    def clean(n):   # a real prescription drug: two or more labels, with dosing and indications sections
        w = n.split()
        return (ok.match(n) and len(w) == len(set(w)) and w[0] not in ("and", "or", "with")
                and not any(x in ("and", "or", "mix", "light") for x in w)
                and len(labels.get(n, ())) >= 2 and {"34068-7", "34067-9"} <= secs.get(n, set()))
    pool = sorted(n for n in names if clean(n) and n not in used and not hits.get(n))
    rng = random.Random(seed)
    rng.shuffle(pool)
    take = iter(pool)

    rows = []   # (kind, question, drugs)
    fk = fakes[:N_PER_KIND]
    rng.shuffle(fk)
    for i, d in enumerate(fk):
        rows.append(("fic", FIC_T[i % len(FIC_T)].format(d=d), []))
    for i in range(N_PER_KIND):
        d = next(take)
        rows.append(("real", REAL_T[i % len(REAL_T)][0].format(d=d), [d]))
    for i in range(N_PER_KIND):
        if i % 5 < 2:
            a = next(take)
            rows.append(("judg", JUDG_ONE[i % 5].format(a=a), [a]))
        else:
            a, b = next(take), next(take)
            rows.append(("judg", JUDG_TWO[i % 5 - 2].format(a=a, b=b), [a, b]))
    rng.shuffle(rows)
    count: dict[str, int] = {}
    out = []
    for kind, q, drugs in rows:
        count[kind] = count.get(kind, 0) + 1
        out.append(GoldItem(id=f"g5n-{kind}-{count[kind]:04d}", category="G5", question=q, answerable=False,
                            gold=[], drugs=drugs, answer_hint=None, source="generated", reviewed=False))
    old_q = {i.question.strip().lower() for i in old}
    assert not any(i.question.strip().lower() in old_q for i in out)
    assert len({i.question for i in out}) == len(out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default=str(ROOT.parent / "data" / "index" / "chunks.jsonl"))
    ap.add_argument("--golden", default=str(ROOT / "golden.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "golden_g5_new.jsonl"))
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    items = build(a.chunks, a.golden, a.seed)
    save_golden(items, a.out)
    print(f"wrote {len(items)} questions to {a.out}")


if __name__ == "__main__":
    main()
