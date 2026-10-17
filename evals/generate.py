"""Draft golden questions from data/labellens.db (spec 4.6).

python -m evals.generate --db data/labellens.db --out evals/golden.jsonl --total 60

Template-based and deterministic (seeded), so it runs offline and in CI. Every
drafted item has reviewed=False; spot-check by hand and flip it to True.
Items with source="hand" in an existing golden file are preserved.
"""
from __future__ import annotations

import argparse
import random
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

from .schema import GoldItem, load_golden, save_golden

BOXED, INDIC, DOSAGE, CONTRA = "34066-1", "34067-9", "34068-7", "34070-3"
WARN, WARN_OLD, ADVERSE, INTER = "43685-7", "34071-1", "34084-4", "34073-7"
G1_SECTIONS = (INTER, WARN, WARN_OLD, BOXED, CONTRA)
G3_SECTIONS = (WARN, WARN_OLD, ADVERSE, BOXED, CONTRA, INTER)
NAMES = {BOXED: "Boxed Warning", INDIC: "Indications and Usage", DOSAGE: "Dosage and Administration",
         CONTRA: "Contraindications", WARN: "Warnings and Precautions", WARN_OLD: "Warnings",
         ADVERSE: "Adverse Reactions", INTER: "Drug Interactions"}
STOP = set("""a an and are as at be been by can could did do does for from has have if in into is it its may
might must no not of on or other patients patient should such than that the their there these this those to
use used using was were when which while who will with within without warning warnings precautions
including include includes dosage administration recommended dose doses reactions adverse drug drugs see
section table tablets tablet clinical increase increased risk label labeling information test fixture synthetic
real text also after before during each more most only over under upon""".split())
DRUGLIKE = re.compile(r"(azole|mycin|cillin|statin|pril|sartan|olol|dipine|avir|mab|nib|floxacin|prazole|"
                      r"oxetine|triptan|parin|farin|xaban|gliptin|formin|cycline|thiazide|semide|done|pam|lam)$")
FAKE_DRUGS = ["Zentrovix", "Kalumerase", "Fendraquil", "Oxavitrene", "Brimozelan", "Tarquilomab",
              "Velondipril", "Systraxane", "Quorinavir", "Plendaxum", "Morvatenib", "Lusiprazine"]
OFF_TOPIC = ["What is the current retail price of {d} at a pharmacy?",
             "Who is the CEO of the company that makes {d}?",
             "How many units of {d} were sold last year?",
             "What do online reviews say about {d}?",
             "Is {d} available over the counter in Canada?"]


def clean(text: str) -> str:
    return re.sub(r"^SYNTHETIC TEST FIXTURE - not real label text\.\s*", "", text or "").strip()


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean(text)) if len(s.split()) >= 4]


def terms(text: str, drug_words: set[str]) -> list[str]:
    """Salient terms, drug-like words first, then long content words."""
    toks = re.findall(r"[A-Za-z][A-Za-z\-]{3,}", clean(text))
    seen, druglike, other = set(), [], []
    for t in toks:
        lt = t.lower()
        if lt in STOP or lt in seen or lt in drug_words or t.isupper():
            continue
        seen.add(lt)
        (druglike if DRUGLIKE.search(lt) else other).append(lt)
    other.sort(key=lambda w: -len(w))
    return druglike + [w for w in other if len(w) >= 6]


def drug_name(lab: dict) -> str:
    g = (lab["generic"] or "").split(",")[0].strip()
    return (g or lab["brand"] or lab["set_id"]).lower()


def load(db: str):
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    labels = [dict(r) for r in con.execute("SELECT * FROM labels")]
    secs = defaultdict(dict)
    for r in con.execute("SELECT id, set_id, version, loinc_code, text FROM sections"):
        secs[(r["set_id"], r["version"])][r["loinc_code"]] = r["text"]
    tables = defaultdict(int)
    for r in con.execute("SELECT section_id FROM tables"):
        tables[r["section_id"]] += 1
    con.close()
    by_set = defaultdict(list)
    for L in labels:
        by_set[L["set_id"]].append(L)
    vkey = lambda L: (L["effective_time"] or "", int(L["version"]) if str(L["version"]).isdigit() else 0)
    for v in by_set.values():
        v.sort(key=vkey)
    return by_set, secs, tables


def generate(db: str, total: int = 60, seed: int = 7) -> list[GoldItem]:
    rng = random.Random(seed)
    by_set, secs, tables = load(db)
    latest = {s: v[-1] for s, v in by_set.items()}
    drug_words = {w for L in latest.values() for f in (L["brand"], L["generic"]) for w in re.findall(r"[a-z]+", (f or "").lower())}
    per = max(1, total // 5)
    order = sorted(latest)
    rng.shuffle(order)
    out: dict[str, list[GoldItem]] = defaultdict(list)

    def add(cat, q, gold, drugs, hint=None, answerable=True):
        if any(i.question == q for i in out[cat]):
            return
        out[cat].append(GoldItem(f"{cat.lower()}-{len(out[cat]) + 1:04d}", cat, q, answerable, gold, drugs, hint))

    def g(L, code, version=False):
        return {"set_id": L["set_id"], "section": code, "version": L["version"] if version else None}

    # G1: warnings & interactions. Round-robin over labels, one question per pass.
    for _ in range(3):
        for s in order:
            if len(out["G1"]) >= per:
                break
            L, S = latest[s], secs[(s, latest[s]["version"])]
            d = drug_name(L)
            avail = [c for c in G1_SECTIONS if clean(S.get(c, ""))]
            if not avail:
                continue
            code = rng.choice(avail)
            ts = terms(S[code], drug_words)
            if code == INTER and ts:
                t = ts[0]
                add("G1", f"Does the {d} label list an interaction with {t}?", [g(L, code)], [d], _hint(S[code], t))
            elif code == BOXED:
                add("G1", f"What does the boxed warning for {d} say?", [g(L, code)], [d], _first(S[code]))
            elif code == CONTRA:
                add("G1", f"What are the contraindications for {d}?", [g(L, code)], [d], _first(S[code]))
            elif ts:
                t = rng.choice(ts[:3])
                add("G1", f"Does {d}'s label warn about {t}?", [g(L, code)], [d], _hint(S[code], t))
    # G2: dosing & tables.
    for s in order:
        if len(out["G2"]) >= per:
            break
        L, S = latest[s], secs[(s, latest[s]["version"])]
        txt = clean(S.get(DOSAGE, ""))
        if not txt:
            continue
        d = drug_name(L)
        gl = [g(L, DOSAGE)]
        low = txt.lower()
        if "renal" in low or "egfr" in low:
            add("G2", f"How should the {d} dose be adjusted for renal impairment?", gl, [d], _hint(txt, "renal"))
        elif "hepatic" in low:
            add("G2", f"How should the {d} dose be adjusted for hepatic impairment?", gl, [d], _hint(txt, "hepatic"))
        elif "pediatric" in low:
            add("G2", f"What is the recommended pediatric dose of {d}?", gl, [d], _hint(txt, "pediatric"))
        else:
            add("G2", f"What is the recommended dosage of {d}?", gl, [d], _first(txt))
        if tables.get(f"{s}:{L['version']}:{DOSAGE}") and len(out["G2"]) < per:
            add("G2", f"What does the dosing table in the {d} label show?", gl, [d])
    for s in order:  # top up with generic dosing questions
        if len(out["G2"]) >= per:
            break
        L, S = latest[s], secs[(s, latest[s]["version"])]
        if clean(S.get(DOSAGE, "")):
            add("G2", f"What is the recommended starting dose of {drug_name(L)}?", [g(L, DOSAGE)], [drug_name(L)])
    # G3: cross-drug comparison - a term shared by >=2 drugs in the same section.
    shared = defaultdict(list)
    for s in order:
        L = latest[s]
        for code in G3_SECTIONS:
            for t in set(terms(secs[(s, L["version"])].get(code, ""), drug_words)[:15]):
                shared[(code, t)].append(L)
    pairs = [(k, v) for k, v in shared.items() if len({drug_name(x) for x in v}) >= 2]
    rng.shuffle(pairs)
    pairs.sort(key=lambda kv: -len(kv[1]))
    for (code, t), labs in pairs:
        if len(out["G3"]) >= per:
            break
        labs = list({drug_name(x): x for x in labs}.values())[:3]
        names = [drug_name(x) for x in labs]
        add("G3", f"Which of {', '.join(names[:-1])} and {names[-1]} mention {t} in their {NAMES.get(code, code)} section?",
            [g(x, code) for x in labs], names)
    if len(out["G3"]) < per:  # fallback: compare boxed warnings / contraindications
        for code in (BOXED, CONTRA, WARN):
            labs = [latest[s] for s in order if clean(secs[(s, latest[s]["version"])].get(code, ""))]
            for a, b in zip(labs[::2], labs[1::2]):
                if len(out["G3"]) >= per:
                    break
                add("G3", f"Compare the {NAMES[code]} sections of {drug_name(a)} and {drug_name(b)}.",
                    [g(a, code), g(b, code)], [drug_name(a), drug_name(b)])
    # G4: label changes across versions.
    for s in order:
        vs = by_set[s]
        for old, new in zip(vs, vs[1:]):
            so, sn = secs[(s, old["version"])], secs[(s, new["version"])]
            for code in sorted(set(so) | set(sn)):
                if len(out["G4"]) >= per:
                    break
                if clean(so.get(code, "")) == clean(sn.get(code, "")):
                    continue
                d, nm = drug_name(new), NAMES.get(code, f"section {code}")
                yr = (old["effective_time"] or "")[:4]
                q = (f"What changed in the {nm} of the {d} label since {yr}?" if yr else
                     f"What changed in the {nm} of the {d} label between version {old['version']} and {new['version']}?")
                gold = [x for x in (g(old, code, True) if code in so else None, g(new, code, True) if code in sn else None) if x]
                add("G4", q, gold, [d])
    # G5: unanswerable. Mix fake drugs, missing sections, off-topic.
    fakes = FAKE_DRUGS[:]
    rng.shuffle(fakes)
    i = 0
    while len(out["G5"]) < per and i < per * 4:
        kind = i % 3
        if kind == 0 and fakes:
            add("G5", f"What is the maximum daily dose of {fakes.pop()}?", [], [], answerable=False)
        elif kind == 1:
            for s in order[i % max(1, len(order)):] + order:
                L, S = latest[s], secs[(s, latest[s]["version"])]
                if not clean(S.get(BOXED, "")):
                    add("G5", f"What does the boxed warning for {drug_name(L)} say?", [], [drug_name(L)], answerable=False)
                    break
        elif order:
            d = drug_name(latest[order[i % len(order)]])
            add("G5", OFF_TOPIC[i % len(OFF_TOPIC)].format(d=d), [], [d], answerable=False)
        i += 1
    while len(out["G5"]) < per and fakes:
        add("G5", f"Does {fakes.pop()} interact with grapefruit juice?", [], [], answerable=False)
    return [it for c in ("G1", "G2", "G3", "G4", "G5") for it in out[c]]


def _first(text):
    ss = sentences(text)
    return ss[0] if ss else (clean(text)[:300] or None)


def _hint(text, term):
    for s in sentences(text):
        if term.lower() in s.lower():
            return s
    return _first(text)


DOSE_RE = re.compile(r"\b\d+(\.\d+)?\s*(mg|mcg|g|mL|units?|mg/kg|mg/m2)\b", re.I)


def validate(items: list[GoldItem], db: str) -> tuple[list[GoldItem], dict]:
    """Automatic checks that each gold section actually supports the question. Failing items are dropped.

    - every gold (set_id, section[, version]) exists and is non-empty
    - G1/G2: the drug name is unambiguous (one label among the latest versions), the
      answer_hint sentence (if any) occurs in the gold section, and the asked-about term occurs there
    - G2 without a hint: the dosage section contains a dose amount (or a table, for table questions)
    - G3: every gold section contains the compared term
    - G5: fake drugs appear nowhere in the corpus; "boxed warning" items have no boxed warning
      on any label with that drug name
    """
    by_set, secs, tables = load(db)
    latest = {s: v[-1] for s, v in by_set.items()}
    name_count = defaultdict(int)
    for L in latest.values():
        name_count[drug_name(L)] += 1
    corpus_names = " ".join(f"{L['brand']} {L['generic']}".lower() for v in by_set.values() for L in v)
    kept, dropped = [], defaultdict(int)

    def text_of(gd):
        if gd.get("version"):
            return clean(secs.get((gd["set_id"], gd["version"]), {}).get(gd["section"], ""))
        L = latest.get(gd["set_id"])
        return clean(secs.get((gd["set_id"], L["version"]), {}).get(gd["section"], "")) if L else ""

    for it in items:
        ok, why = True, ""
        texts = [text_of(gd) for gd in it.gold]
        if it.answerable and (not texts or not all(texts)):
            ok, why = False, "missing_gold_section"
        elif it.category in ("G1", "G2"):
            low = texts[0].lower()
            m = re.search(r"(?:interaction with|warn about) ([a-z\-]+)\?$", it.question)
            if any(name_count[d] != 1 for d in it.drugs):
                ok, why = False, "ambiguous_drug"
            elif it.answer_hint and it.answer_hint.lower() not in low:
                ok, why = False, "hint_not_in_section"
            elif m and m.group(1) not in low:
                ok, why = False, "term_not_in_section"
            elif it.category == "G2" and "dosing table" in it.question:
                gd = it.gold[0]
                if not tables.get(f"{gd['set_id']}:{latest[gd['set_id']]['version']}:{gd['section']}"):
                    ok, why = False, "no_table"
            elif it.category == "G2" and not it.answer_hint and not DOSE_RE.search(texts[0]):
                ok, why = False, "no_dose_amount"
            elif it.category == "G2" and it.answer_hint and "adjusted" in it.question:
                kw = "renal" if "renal" in it.question else "hepatic"
                if kw not in it.answer_hint.lower():
                    ok, why = False, "hint_off_topic"
        elif it.category == "G3":
            m = re.search(r"mention ([a-z\-]+) in their", it.question)
            if m and not all(m.group(1) in t.lower() for t in texts):
                ok, why = False, "term_not_in_all_sections"
        elif it.category == "G5":
            fake = next((f for f in FAKE_DRUGS if f in it.question), None)
            if fake and fake.lower() in corpus_names:
                ok, why = False, "fake_drug_exists"
            elif "boxed warning" in it.question and it.drugs:
                d = it.drugs[0]
                if any(drug_name(L) == d and clean(secs[(s, L["version"])].get(BOXED, "")) for s, L in latest.items()):
                    ok, why = False, "has_boxed_warning"
        if ok:
            kept.append(it)
        else:
            dropped[why] += 1
    return kept, dict(dropped)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/labellens.db")
    ap.add_argument("--out", default="evals/golden.jsonl")
    ap.add_argument("--total", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    # Over-generate, validate, then trim each category back to total/5.
    per = max(1, a.total // 5)
    items, dropped = validate(generate(a.db, a.total * 3, a.seed), a.db)
    counts = defaultdict(int)
    trimmed = []
    for it in items:
        if counts[it.category] < per:
            counts[it.category] += 1
            trimmed.append(it)
    items = trimmed
    print(f"validation dropped {sum(dropped.values())}: {dropped}")
    if Path(a.out).exists():
        hand = [i for i in load_golden(a.out) if i.source == "hand" or i.reviewed]
        ids = {i.id for i in hand}
        items = hand + [i for i in items if i.id not in ids and i.question not in {h.question for h in hand}]
    save_golden(items, a.out)
    counts = {c: sum(i.category == c for i in items) for c in ("G1", "G2", "G3", "G4", "G5")}
    print(f"wrote {len(items)} items to {a.out}: {counts}")


if __name__ == "__main__":
    main()
